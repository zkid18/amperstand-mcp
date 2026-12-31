"""Single-user OAuth 2.1 authorization server for the remote MCP server.

There is one account: whoever knows the connector password. Claude registers itself (dynamic
client registration, or its Client ID Metadata Document), sends the browser to `/authorize`, and
gets tokens only after the password is typed there.

Client ids, authorization codes and tokens are signed with TOKEN_SECRET instead of being stored.
A small SQLite file holds what signatures can't express: which codes were used and which refresh
token of each sign-in is current. A refresh token that is replayed after rotation ends its sign-in.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import html
import json
import re
import secrets
import sqlite3
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from mcp.server.auth.provider import AccessToken
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route

SCOPE = "vault.read"
CODE_TTL = 5 * 60
ACCESS_TTL = 60 * 60
REFRESH_TTL = 30 * 24 * 60 * 60
# Claude may repeat a refresh whose response got lost; the previous token is accepted this long.
REFRESH_GRACE = 60
MAX_BODY = 64 * 1024

# Where Claude's hosted apps send the browser back after sign-in.
HOSTED_CALLBACKS = frozenset(
    {"https://claude.ai/api/mcp/auth_callback", "https://claude.com/api/mcp/auth_callback"}
)
# Hosts whose Client ID Metadata Documents are accepted: Claude's own. They are never fetched,
# because redirects are limited to Claude's callbacks and loopback in any case.
CIMD_HOSTS = frozenset({"claude.ai", "claude.com"})
LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})

FAILED_LOGIN_LIMIT = 10
FAILED_LOGIN_WINDOW = 10 * 60


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _is_loopback(uri: str) -> bool:
    try:
        u = urlsplit(uri)
        return u.scheme == "http" and u.hostname in LOOPBACK and not u.username and not u.fragment
    except ValueError:
        return False


def redirect_allowed(uri: str) -> bool:
    """Only Claude's hosted callbacks, and loopback for Claude Code."""
    return uri in HOSTED_CALLBACKS or _is_loopback(uri)


def _same_redirect(requested: str, registered: str) -> bool:
    """Exact match, except that a loopback port may differ (RFC 8252 section 7.3)."""
    if requested == registered:
        return True
    if not (_is_loopback(requested) and _is_loopback(registered)):
        return False
    a, b = urlsplit(requested), urlsplit(registered)
    return (a.hostname, a.path) == (b.hostname, b.path)


@dataclass(frozen=True)
class Client:
    name: str
    redirect_uris: tuple[str, ...] | None  # None: any allowed redirect

    def allows(self, uri: str) -> bool:
        if not redirect_allowed(uri):
            return False
        return self.redirect_uris is None or any(_same_redirect(uri, r) for r in self.redirect_uris)


class GrantStore:
    """Used authorization codes and the current refresh token of each sign-in."""

    def __init__(self, path: str) -> None:
        self._db = sqlite3.connect(path, isolation_level=None)
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS used_codes (id TEXT PRIMARY KEY, expires INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS grants (
                id TEXT PRIMARY KEY, current TEXT NOT NULL, previous TEXT,
                rotated INTEGER NOT NULL, expires INTEGER NOT NULL
            );
            """
        )

    def use_code(self, code_id: str, expires: int, now: int) -> bool:
        """Mark a code as used. False if it already was."""
        self._db.execute("DELETE FROM used_codes WHERE expires < ?", (now,))
        cur = self._db.execute("INSERT OR IGNORE INTO used_codes VALUES (?, ?)", (code_id, expires))
        return cur.rowcount == 1

    def create(self, grant: str, token_id: str, expires: int, now: int) -> None:
        self._db.execute("DELETE FROM grants WHERE expires < ?", (now,))
        self._db.execute("INSERT INTO grants VALUES (?, ?, NULL, ?, ?)", (grant, token_id, now, expires))

    def rotate(self, grant: str, presented: str, new: str, expires: int, now: int) -> str | None:
        """Return the id of the refresh token to hand out: `new`, now current.

        A retry with the previous token soon after gets the current one again, so two refreshes at
        once don't sign Claude out. Any other old token is a replay: it ends the sign-in (None).
        """
        row = self._db.execute("SELECT current, previous, rotated FROM grants WHERE id = ?", (grant,)).fetchone()
        if row is None:
            return None
        current, previous, rotated = row
        if presented == current:
            self._db.execute(
                "UPDATE grants SET current = ?, previous = ?, rotated = ?, expires = ? WHERE id = ?",
                (new, current, now, expires, grant),
            )
            return new
        if presented == previous and now - rotated <= REFRESH_GRACE:
            return current
        self.revoke(grant)
        return None

    def active(self, grant: str) -> bool:
        return self._db.execute("SELECT 1 FROM grants WHERE id = ?", (grant,)).fetchone() is not None

    def revoke(self, grant: str) -> None:
        self._db.execute("DELETE FROM grants WHERE id = ?", (grant,))


class OAuthServer:
    """The endpoints Claude and the browser use, and the token check for `/mcp`."""

    def __init__(
        self,
        *,
        base_url: str,
        password: str,
        token_secret: str,
        store: GrantStore,
        clock: Callable[[], float] = time.time,
        login_delay: float = 1.0,
    ) -> None:
        self.base = base_url.rstrip("/")
        self.resource = f"{self.base}/mcp"
        self._password = password.encode()
        self._key = token_secret.encode()
        self._store = store
        self._clock = clock
        self._login_delay = login_delay
        self._failures: deque[float] = deque()

    # ── signed values ──────────────────────────────────────────────

    def _now(self) -> int:
        return int(self._clock())

    def _sign(self, kind: str, ttl: int, **claims: Any) -> str:
        body = _b64(json.dumps({**claims, "t": kind, "exp": self._now() + ttl}, separators=(",", ":")).encode())
        return f"{body}.{_b64(self._mac(body))}"

    def _mac(self, body: str) -> bytes:
        return hmac.new(self._key, b"amperstand-mcp.v1." + body.encode(), hashlib.sha256).digest()

    def _verify(self, kind: str, value: str | None) -> dict[str, Any] | None:
        if not value or len(value) > 8192 or not value.isascii():
            return None
        body, dot, sig = value.partition(".")
        try:
            if not dot or not hmac.compare_digest(_unb64(sig), self._mac(body)):
                return None
            claims = json.loads(_unb64(body))
        except ValueError:
            return None
        return claims if claims.get("t") == kind and claims.get("exp", 0) > self._now() else None

    def _client(self, client_id: str) -> Client | None:
        if client_id.startswith("https://"):
            try:
                host = urlsplit(client_id).hostname
            except ValueError:
                return None
            return Client(f"Claude ({host})", None) if host in CIMD_HOSTS else None
        claims = self._verify("client", client_id)
        return Client(claims["name"], tuple(claims["uris"])) if claims else None

    # ── token check (mcp.server.auth.provider.TokenVerifier) ───────

    async def verify_token(self, token: str) -> AccessToken | None:
        claims = self._verify("access", token)
        if not claims or claims.get("aud") != self.resource or not self._store.active(claims["g"]):
            return None
        return AccessToken(
            token=token,
            client_id=claims["g"],
            scopes=[SCOPE],
            expires_at=claims["exp"],
            resource=self.resource,
            subject="owner",
        )

    # ── routes ─────────────────────────────────────────────────────

    def routes(self) -> list[Route]:
        return [
            # Both forms: Claude probes the bare path too when a proxy drops the 401 header.
            Route("/.well-known/oauth-protected-resource", self._resource_metadata, methods=["GET"]),
            Route("/.well-known/oauth-protected-resource/mcp", self._resource_metadata, methods=["GET"]),
            Route("/.well-known/oauth-authorization-server", self._server_metadata, methods=["GET"]),
            Route("/register", self._register, methods=["POST"]),
            Route("/authorize", self._authorize_page, methods=["GET"]),
            Route("/authorize", self._authorize_submit, methods=["POST"]),
            Route("/token", self._token, methods=["POST"]),
        ]

    async def _resource_metadata(self, _: Request) -> Response:
        return JSONResponse(
            {
                "resource": self.resource,
                "authorization_servers": [self.base],
                "scopes_supported": [SCOPE],
                "bearer_methods_supported": ["header"],
                "resource_name": "Amperstand vault (read-only)",
            }
        )

    async def _server_metadata(self, _: Request) -> Response:
        return JSONResponse(
            {
                "issuer": self.base,
                "authorization_endpoint": f"{self.base}/authorize",
                "token_endpoint": f"{self.base}/token",
                "registration_endpoint": f"{self.base}/register",
                "response_types_supported": ["code"],
                "grant_types_supported": ["authorization_code", "refresh_token"],
                "code_challenge_methods_supported": ["S256"],
                "token_endpoint_auth_methods_supported": ["none"],
                "scopes_supported": [SCOPE, "offline_access"],
                "client_id_metadata_document_supported": True,
                "authorization_response_iss_parameter_supported": True,
            }
        )

    async def _register(self, request: Request) -> Response:
        try:
            meta = json.loads(await _read_body(request))
            uris = meta["redirect_uris"]
            valid = isinstance(uris, list) and 0 < len(uris) <= 10 and all(isinstance(u, str) for u in uris)
        except (ValueError, KeyError, TypeError):
            return _error("invalid_client_metadata", "Send a JSON body with redirect_uris")
        if not valid or not all(redirect_allowed(u) for u in uris):
            return _error("invalid_redirect_uri", "Only Claude's callback and loopback redirects are accepted")
        name = meta.get("client_name")
        name = name[:80] if isinstance(name, str) and name else "MCP client"
        return JSONResponse(
            {
                "client_id": self._sign("client", 10 * 365 * 24 * 3600, name=name, uris=uris),
                "client_id_issued_at": self._now(),
                "client_name": name,
                "redirect_uris": uris,
                "grant_types": ["authorization_code", "refresh_token"],
                "response_types": ["code"],
                "token_endpoint_auth_method": "none",
                "scope": SCOPE,
            },
            status_code=201,
            headers={"cache-control": "no-store"},
        )

    def _check_request(self, p: dict[str, str]) -> Client | Response:
        client = self._client(p["client_id"])
        if client is None:
            return _page("Unknown client", "<p>This sign-in request didn't come from a registered client.</p>", 400)
        if not client.allows(p["redirect_uri"]):
            return _page("Redirect not allowed", "<p>This connector only sends sign-ins back to Claude.</p>", 400)
        # The redirect is trusted from here on, so errors can go back to the client.
        if p["response_type"] != "code":
            return self._back(p, error="unsupported_response_type")
        if p["code_challenge_method"] != "S256" or not re.fullmatch(r"[A-Za-z0-9_-]{43}", p["code_challenge"]):
            return self._back(p, error="invalid_request", error_description="PKCE with S256 is required")
        if p["resource"].rstrip("/") not in ("", self.base, self.resource):
            return self._back(p, error="invalid_target")
        return client

    def _back(self, p: dict[str, str], **params: str) -> Response:
        u = urlsplit(p["redirect_uri"])
        query = [*parse_qsl(u.query, keep_blank_values=True), *params.items(), ("iss", self.base)]
        if p["state"]:
            query.append(("state", p["state"]))
        url = urlunsplit(u._replace(query=urlencode(query)))
        return RedirectResponse(url, status_code=303, headers={"cache-control": "no-store"})

    async def _authorize_page(self, request: Request) -> Response:
        p = _auth_params(request.query_params)
        client = self._check_request(p)
        return client if isinstance(client, Response) else _consent(p, client)

    async def _authorize_submit(self, request: Request) -> Response:
        form = dict(parse_qsl((await _read_body(request)).decode("utf-8", "replace"), keep_blank_values=True))
        p = _auth_params(form)
        client = self._check_request(p)
        if isinstance(client, Response):
            return client
        now = self._clock()
        while self._failures and self._failures[0] < now - FAILED_LOGIN_WINDOW:
            self._failures.popleft()
        if len(self._failures) >= FAILED_LOGIN_LIMIT:
            return _consent(p, client, "Too many wrong passwords. Wait ten minutes and try again.", 429)
        if not hmac.compare_digest(form.get("password", "").strip().encode(), self._password):
            self._failures.append(now)
            await asyncio.sleep(self._login_delay)
            return _consent(p, client, "That password didn't match. Try again.", 401)
        code = self._sign(
            "code",
            CODE_TTL,
            id=secrets.token_urlsafe(16),
            client=hashlib.sha256(p["client_id"].encode()).hexdigest(),
            redirect=p["redirect_uri"],
            challenge=p["code_challenge"],
        )
        return self._back(p, code=code)

    async def _token(self, request: Request) -> Response:
        form = dict(parse_qsl((await _read_body(request)).decode("utf-8", "replace")))
        client_hash = hashlib.sha256(form.get("client_id", "").encode()).hexdigest()
        if form.get("resource", "").rstrip("/") not in ("", self.base, self.resource):
            return _error("invalid_target", "Unknown resource")
        now = self._now()
        match form.get("grant_type"):
            case "authorization_code":
                code = self._verify("code", form.get("code"))
                challenge = _b64(hashlib.sha256(form.get("code_verifier", "").encode()).digest())
                if (
                    code is None
                    or code["client"] != client_hash
                    or code["redirect"] != form.get("redirect_uri")
                    or not hmac.compare_digest(code["challenge"], challenge)
                    or not self._store.use_code(code["id"], code["exp"], now)
                ):
                    return _error("invalid_grant", "The code is invalid, expired or already used")
                grant, token_id = secrets.token_urlsafe(16), secrets.token_urlsafe(16)
                self._store.create(grant, token_id, now + REFRESH_TTL, now)
            case "refresh_token":
                old = self._verify("refresh", form.get("refresh_token"))
                token_id = None
                if old and old["client"] == client_hash:
                    new = secrets.token_urlsafe(16)
                    token_id = self._store.rotate(old["g"], old["id"], new, now + REFRESH_TTL, now)
                if token_id is None:
                    return _error("invalid_grant", "The refresh token is invalid, expired or already used")
                grant = old["g"]
            case _:
                return _error("unsupported_grant_type", "Use authorization_code or refresh_token")
        return JSONResponse(
            {
                "access_token": self._sign("access", ACCESS_TTL, g=grant, aud=self.resource),
                "token_type": "Bearer",
                "expires_in": ACCESS_TTL,
                "refresh_token": self._sign("refresh", REFRESH_TTL, g=grant, id=token_id, client=client_hash),
                "scope": SCOPE,
            },
            headers={"cache-control": "no-store"},
        )


# ── helpers ────────────────────────────────────────────────────────

_PARAMS = (
    "response_type",
    "client_id",
    "redirect_uri",
    "state",
    "code_challenge",
    "code_challenge_method",
    "scope",
    "resource",
)


def _auth_params(source: Any) -> dict[str, str]:
    return {k: source.get(k) or "" for k in _PARAMS}


async def _read_body(request: Request) -> bytes:
    body = b""
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY:
            raise HTTPException(413)
    return body


def _error(code: str, description: str) -> Response:
    return JSONResponse(
        {"error": code, "error_description": description}, status_code=400, headers={"cache-control": "no-store"}
    )


def _page(title: str, body: str, status: int = 200) -> Response:
    # No form-action in the policy: browsers apply it to the redirect after the form is sent,
    # which would block the way back to Claude.
    return HTMLResponse(
        f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title>
<style>:root{{color-scheme:light dark}}body{{font:16px/1.5 system-ui,sans-serif;max-width:28rem;margin:3rem auto;padding:0 1rem}}
input{{width:100%;padding:.6rem;font-size:1rem;box-sizing:border-box}}button{{margin-top:1rem;padding:.6rem 1.2rem;font-size:1rem}}
.err{{color:#c62828}}.note{{opacity:.75;font-size:.9rem}}</style></head><body><h1>{html.escape(title)}</h1>{body}</body></html>""",
        status_code=status,
        headers={
            "cache-control": "no-store",
            "content-security-policy": "default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'",
            "referrer-policy": "no-referrer",
            "x-content-type-options": "nosniff",
            "x-frame-options": "DENY",
        },
    )


def _consent(p: dict[str, str], client: Client, error: str = "", status: int = 200) -> Response:
    hidden = "".join(f'<input type="hidden" name="{k}" value="{html.escape(v)}">' for k, v in p.items())
    target = urlsplit(p["redirect_uri"])
    local = (
        '<p class="err">That address is a program on this computer. Go on only if you just started '
        "this sign-in from Claude Code.</p>"
        if _is_loopback(p["redirect_uri"])
        else ""
    )
    return _page(
        "Let Claude read your vault?",
        f"""<p><strong>{html.escape(client.name)}</strong> wants to search and read your Amperstand vault.
It can't add, change or delete anything.</p>
<p>You'll be sent back to <strong>{html.escape(target.netloc)}</strong>.</p>{local}
{f'<p class="err" role="alert">{html.escape(error)}</p>' if error else ""}
<form method="post" action="/authorize">{hidden}
<label for="pw">Connector password</label>
<input id="pw" type="password" name="password" autocomplete="current-password" required autofocus>
<button type="submit">Allow</button></form>
<p class="note">This is the password the installer showed you, not your vault's API key.</p>""",
        status,
    )
