"""The remote server end to end: a real HTTP server, the OAuth sign-in Claude does, a real MCP client."""

from __future__ import annotations

import base64
import hashlib
import secrets
import socket
import threading
import time
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
import uvicorn
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client
from test_server import API_KEY, DOC, DOC_ID, HIT, FakeVault, text

from amperstand_mcp.client import VaultConfig, VaultError
from amperstand_mcp.oauth import ACCESS_TTL, REFRESH_GRACE, REFRESH_TTL, GrantStore, OAuthServer, redirect_allowed
from amperstand_mcp.remote import RemoteConfig, build_app

PASSWORD = "correct-horse-battery-staple"
SECRET = "s" * 64
CLAUDE = "https://claude.ai/api/mcp/auth_callback"
ALL_ROUTES = {
    ("GET", "/vault"): httpx.Response(200, json={"items": [{k: v for k, v in DOC.items() if k != "body"}], "next_cursor": None}),
    ("POST", "/vault/search/hybrid"): httpx.Response(200, json={"results": [HIT]}),
    ("POST", "/vault/search"): httpx.Response(200, json={"results": [HIT]}),
    ("POST", "/vault/search/semantic"): httpx.Response(200, json={"results": [HIT]}),
    ("GET", f"/vault/{DOC_ID}"): httpx.Response(200, json=DOC),
    ("GET", f"/vault/{DOC_ID}/related"): httpx.Response(200, json={"results": [HIT]}),
    ("GET", "/vault/authors"): httpx.Response(200, json={"items": [{"author": "Ann Lee", "docs": 1, "last_captured": None}]}),
    ("GET", "/sync/status"): httpx.Response(200, json={"mailboxes": [], "feeds": [], "types": []}),
}


class Site:
    """The app on a real port, with the vault faked behind it."""

    def __init__(self, tmp_path):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.base = f"http://127.0.0.1:{port}"
        self.vault = FakeVault(ALL_ROUTES)
        config = RemoteConfig(
            vault=VaultConfig("http://vault.test", API_KEY, self.base),
            public_url=self.base,
            password=PASSWORD,
            token_secret=SECRET,
            state_path=":memory:",
            port=port,
        )
        # SQLite connections stay on the thread that made them, as in production.
        self._server = None
        ready = threading.Event()

        def serve():
            app = build_app(config, transport=httpx.MockTransport(self.vault), login_delay=0)
            self._server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
            ready.set()
            self._server.run()

        self._thread = threading.Thread(target=serve, daemon=True)
        self._thread.start()
        ready.wait(10)
        while not self._server.started:
            time.sleep(0.01)
        self.http = httpx.Client(base_url=self.base)

    def close(self):
        self.http.close()
        self._server.should_exit = True
        self._thread.join(10)

    def register(self, *uris: str) -> str:
        r = self.http.post("/register", json={"client_name": "Claude", "redirect_uris": list(uris or [CLAUDE])})
        assert r.status_code == 201, r.text
        return r.json()["client_id"]

    def authorize(self, client_id: str, challenge: str, *, password: str | None = PASSWORD, **changes) -> httpx.Response:
        params = {
            "response_type": "code",
            "client_id": client_id,
            "redirect_uri": CLAUDE,
            "state": "st4te&=",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "scope": "vault.read offline_access",
            "resource": f"{self.base}/mcp",
            **changes,
        }
        if password is None:
            return self.http.get("/authorize", params=params)
        return self.http.post("/authorize", data={**params, "password": password})

    def sign_in(self, client_id: str | None = None) -> tuple[str, dict]:
        client_id = client_id or self.register()
        verifier, challenge = pkce()
        code = code_from(self.authorize(client_id, challenge))
        r = self.exchange(client_id, code, verifier)
        assert r.status_code == 200, r.text
        return client_id, r.json()

    def exchange(self, client_id: str, code: str, verifier: str, redirect: str = CLAUDE) -> httpx.Response:
        data = {
            "grant_type": "authorization_code",
            "client_id": client_id,
            "code": code,
            "code_verifier": verifier,
            "redirect_uri": redirect,
            "resource": f"{self.base}/mcp",
        }
        return self.http.post("/token", data=data)

    def refresh(self, client_id: str, token: str) -> httpx.Response:
        return self.http.post("/token", data={"grant_type": "refresh_token", "client_id": client_id, "refresh_token": token})

    def mcp_status(self, token: str | None, **headers) -> int:
        if token:
            headers["Authorization"] = f"Bearer {token}"
        headers |= {"Accept": "application/json, text/event-stream"}
        body = {"jsonrpc": "2.0", "id": 1, "method": "ping"}
        return self.http.post("/mcp", json=body, headers=headers).status_code


def pkce() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(48)
    return verifier, base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")


def code_from(r: httpx.Response) -> str:
    assert r.status_code == 303, r.text
    assert r.headers["location"].startswith(CLAUDE + "?")
    query = parse_qs(urlsplit(r.headers["location"]).query)
    assert query["state"] == ["st4te&="]
    return query["code"][0]


@pytest.fixture
def site(tmp_path):
    s = Site(tmp_path)
    yield s
    s.close()


@pytest.fixture
def anyio_backend():
    return "asyncio"


# ── discovery ──────────────────────────────────────────────────────


def test_no_token_gets_a_401_that_leads_to_the_sign_in(site):
    r = site.http.post("/mcp", json={})
    assert r.status_code == 401
    challenge = r.headers["www-authenticate"]
    url = challenge.split('resource_metadata="')[1].split('"')[0]
    resource = site.http.get(url).json()
    assert resource["resource"] == f"{site.base}/mcp"
    assert resource == site.http.get("/.well-known/oauth-protected-resource").json()
    issuer = resource["authorization_servers"][0]
    meta = site.http.get(f"{issuer}/.well-known/oauth-authorization-server").json()
    assert meta["issuer"] == issuer == site.base
    assert meta["code_challenge_methods_supported"] == ["S256"]
    assert meta["client_id_metadata_document_supported"] is True and "none" in meta["token_endpoint_auth_methods_supported"]
    assert site.vault.requests == []


# ── the tools, after a sign-in ─────────────────────────────────────


@pytest.mark.anyio
async def test_signed_in_client_can_use_every_tool_and_only_reads(site):
    _, tokens = site.sign_in()
    headers = {"Authorization": f"Bearer {tokens['access_token']}"}
    async with create_mcp_http_client(headers=headers) as http:
        async with Client(streamable_http_client(f"{site.base}/mcp", http_client=http)) as client:
            tools = (await client.list_tools()).tools
            assert {t.name for t in tools} == {
                "amperstand_search",
                "amperstand_get_doc",
                "amperstand_related_docs",
                "amperstand_list_recent",
                "amperstand_list_authors",
                "amperstand_sync_status",
            }
            assert all(t.annotations.read_only_hint for t in tools)
            found = await client.call_tool("amperstand_search", {"query": "hardware"})
            for mode in ("keyword", "semantic"):
                assert not (await client.call_tool("amperstand_search", {"query": "x", "mode": mode})).is_error
            doc = await client.call_tool("amperstand_get_doc", {"doc_id": DOC_ID})
            related = await client.call_tool("amperstand_related_docs", {"doc_id": DOC_ID})
            recent = await client.call_tool("amperstand_list_recent", {"author": "ann"})
            authors = await client.call_tool("amperstand_list_authors", {})
            sync = await client.call_tool("amperstand_sync_status", {})
    for result in (found, doc, related, recent):
        assert not result.is_error and DOC_ID in text(result) and API_KEY not in text(result)
    assert not authors.is_error and "Ann Lee" in text(authors)
    assert not sync.is_error and "## Mailboxes" in text(sync)
    # Links open the vault's public address, not the loopback one.
    assert f"{site.base}/ui/#/doc/{DOC_ID}" in text(found) and "vault.test" not in text(found)
    assert {(r.method, r.url.path) for r in site.vault.requests} == set(ALL_ROUTES)
    assert all(r.headers["Authorization"] == f"Bearer {API_KEY}" for r in site.vault.requests)


# ── who gets in ────────────────────────────────────────────────────


def test_bad_tokens_are_refused(site):
    client_id, tokens = site.sign_in()
    good = tokens["access_token"]
    body, sig = good.split(".")
    assert site.mcp_status(good) == 200
    for bad in (None, "x", "é", API_KEY, PASSWORD, tokens["refresh_token"], client_id, f"{body}.{sig[:-2]}AA", f"{body}x.{sig}"):
        if bad == "é":
            r = site.http.post("/mcp", json={}, headers={"Authorization": "Bearer é".encode()})
            assert r.status_code == 401
        else:
            assert site.mcp_status(bad) == 401
    assert site.vault.requests == []


def test_consent_page_asks_first_and_names_where_it_returns(site):
    _, challenge = pkce()
    r = site.authorize(site.register(), challenge, password=None)
    assert r.status_code == 200 and "location" not in r.headers
    assert "claude.ai" in r.text and 'type="password"' in r.text
    assert r.headers["x-frame-options"] == "DENY"
    # Chromium applies form-action to the redirect that follows, which would stop the return to Claude.
    assert "form-action" not in r.headers["content-security-policy"]


def test_consent_page_escapes_the_client_name(site):
    r = site.http.post("/register", json={"client_name": "<script>x</script>", "redirect_uris": [CLAUDE]})
    page = site.authorize(r.json()["client_id"], pkce()[1], password=None).text
    assert "<script>" not in page and "&lt;script&gt;" in page


def test_wrong_passwords_get_no_code_and_are_limited(site):
    client_id, (_, challenge) = site.register(), pkce()
    for _ in range(10):
        r = site.authorize(client_id, challenge, password="wrong")
        assert r.status_code == 401 and "location" not in r.headers
    r = site.authorize(client_id, challenge)  # even the right one has to wait now
    assert r.status_code == 429 and "location" not in r.headers


def test_only_claude_and_loopback_can_receive_a_sign_in(site):
    for uri in (
        "https://evil.example/cb",
        "https://claude.ai.evil.example/api/mcp/auth_callback",
        "https://claude.ai/api/mcp/auth_callback?next=https://evil.example",
        "http://localhost@evil.example/callback",
        "http://localhost.evil.example/callback",
        "javascript:alert(1)",
        "http://[bad",
    ):
        assert not redirect_allowed(uri)
        assert site.http.post("/register", json={"redirect_uris": [uri]}).status_code == 400
        r = site.authorize(site.register(), pkce()[1], redirect_uri=uri)
        assert r.status_code == 400 and "location" not in r.headers


def test_claude_metadata_document_client_and_claude_code_loopback(site):
    verifier, challenge = pkce()
    cimd = "https://claude.ai/oauth/claude-code-client-metadata"
    page = site.authorize(cimd, challenge, password=None, redirect_uri="http://localhost:3118/callback")
    assert page.status_code == 200 and "Claude Code" in page.text
    r = site.authorize(cimd, challenge, redirect_uri="http://localhost:3118/callback")
    code = parse_qs(urlsplit(r.headers["location"]).query)["code"][0]
    assert site.exchange(cimd, code, verifier, "http://localhost:3118/callback").status_code == 200
    # Registered without a port, used with one.
    dcr = site.register("http://localhost/callback")
    assert site.authorize(dcr, challenge, redirect_uri="http://localhost:41000/callback").status_code == 303
    assert site.authorize(dcr, challenge, redirect_uri="http://localhost:41000/other").status_code == 400
    assert site.authorize("https://evil.example/client.json", challenge).status_code == 400


def test_pkce_is_required_and_checked(site):
    client_id = site.register()
    verifier, challenge = pkce()
    for changes in ({"code_challenge": ""}, {"code_challenge_method": "plain"}):
        r = site.authorize(client_id, challenge, **changes)
        assert "error=invalid_request" in r.headers["location"] and "code=" not in r.headers["location"]
    code = code_from(site.authorize(client_id, challenge))
    assert site.exchange(client_id, code, pkce()[0]).json()["error"] == "invalid_grant"
    assert site.exchange(site.register("http://localhost/callback"), code, verifier).json()["error"] == "invalid_grant"
    assert site.exchange(client_id, code, verifier, "https://claude.com/api/mcp/auth_callback").status_code == 400
    assert site.exchange(client_id, code, verifier).status_code == 200


def test_a_code_works_once(site):
    client_id = site.register()
    verifier, challenge = pkce()
    code = code_from(site.authorize(client_id, challenge))
    assert site.exchange(client_id, code, verifier).status_code == 200
    assert site.exchange(client_id, code, verifier).json()["error"] == "invalid_grant"


def test_tokens_for_another_server_are_refused(site):
    r = site.authorize(site.register(), pkce()[1], resource="https://other.example/mcp")
    assert "error=invalid_target" in r.headers["location"]


def test_other_host_and_origin_headers_are_refused(site):
    _, tokens = site.sign_in()
    assert site.mcp_status(tokens["access_token"], Host="evil.example") == 421
    assert site.mcp_status(tokens["access_token"], Origin="https://evil.example") == 403
    assert site.mcp_status(tokens["access_token"], Origin="https://claude.ai") == 200


def test_oversized_and_malformed_bodies(site):
    assert site.http.post("/token", content=b"a" * 70_000).status_code == 413
    assert site.http.post("/register", content=b"not json").status_code == 400
    assert site.http.post("/register", json=[1]).status_code == 400
    assert site.http.post("/register", json={"redirect_uris": [1]}).status_code == 400
    assert site.http.post("/token", data={"grant_type": "client_credentials"}).json()["error"] == "unsupported_grant_type"


# ── staying signed in ──────────────────────────────────────────────


def test_refresh_rotates_and_a_replay_ends_the_sign_in(site):
    client_id, first = site.sign_in()
    second = site.refresh(client_id, first["refresh_token"]).json()
    assert site.mcp_status(second["access_token"]) == 200
    # A repeat straight after (a lost response) works, and doesn't invalidate the second token.
    assert site.refresh(client_id, first["refresh_token"]).status_code == 200
    third = site.refresh(client_id, second["refresh_token"]).json()
    # Two rotations old: a replay.
    assert site.refresh(client_id, first["refresh_token"]).json()["error"] == "invalid_grant"
    assert site.refresh(client_id, third["refresh_token"]).json()["error"] == "invalid_grant"
    assert site.mcp_status(third["access_token"]) == 401


def test_replay_of_the_previous_token_after_the_grace_period(tmp_path):
    store = GrantStore(":memory:")
    store.create("g", "a", 1000, 0)
    assert store.rotate("g", "a", "b", 1000, 10) == "b"
    assert store.rotate("g", "a", "c", 1000, 10 + REFRESH_GRACE) == "b"
    assert store.rotate("g", "a", "d", 1000, 11 + REFRESH_GRACE) is None
    assert not store.active("g")


@pytest.mark.anyio
async def test_tokens_expire_and_a_new_secret_signs_everyone_out(tmp_path):
    clock = [1_000_000.0]
    path = str(tmp_path / "grants.db")

    def server(secret=SECRET):
        return OAuthServer(
            base_url="https://v.test", password=PASSWORD, token_secret=secret, store=GrantStore(path), clock=lambda: clock[0]
        )

    a = server()
    a._store.create("g", "r1", int(clock[0]) + REFRESH_TTL, int(clock[0]))
    token = a._sign("access", ACCESS_TTL, g="g", aud=a.resource)
    assert (await a.verify_token(token)).resource == "https://v.test/mcp"
    assert await server().verify_token(token)  # survives a restart
    assert await server("t" * 64).verify_token(token) is None
    assert await a.verify_token(a._sign("access", ACCESS_TTL, g="g", aud="https://other.test/mcp")) is None
    clock[0] += ACCESS_TTL
    assert await a.verify_token(token) is None


# ── settings ───────────────────────────────────────────────────────

ENV = {
    "AMPERSTAND_API_KEY": API_KEY,
    "AMPERSTAND_MCP_PUBLIC_URL": "https://vault.example.com/",
    "AMPERSTAND_MCP_PASSWORD": PASSWORD,
    "AMPERSTAND_MCP_TOKEN_SECRET": SECRET,
}


def test_config_defaults_to_the_vault_on_this_machine():
    c = RemoteConfig.from_env(ENV)
    assert c.public_url == "https://vault.example.com" and c.vault.base_url == "http://127.0.0.1:8765" and c.port == 8766
    old = {**ENV, "AMPERSAND_API_KEY": "old-name"}
    del old["AMPERSTAND_API_KEY"]
    assert RemoteConfig.from_env(old).vault.api_key == "old-name"


@pytest.mark.parametrize(
    ("change", "names"),
    [
        ({"AMPERSTAND_MCP_PUBLIC_URL": "http://vault.example.com"}, "PUBLIC_URL"),
        ({"AMPERSTAND_MCP_PUBLIC_URL": "https://vault.example.com/mcp"}, "PUBLIC_URL"),
        ({"AMPERSTAND_MCP_PASSWORD": "short-pw"}, "PASSWORD"),
        ({"AMPERSTAND_MCP_TOKEN_SECRET": ""}, "TOKEN_SECRET"),
        ({"AMPERSTAND_API_KEY": ""}, "API_KEY"),
    ],
)
def test_config_problems_name_the_setting_and_no_value(change, names):
    with pytest.raises(VaultError, match=names) as e:
        RemoteConfig.from_env({**ENV, **change})
    for secret in (API_KEY, PASSWORD, SECRET, "short-pw"):
        assert secret not in str(e.value)
