"""Remote MCP server: the same tools over HTTPS, for claude.ai, the mobile apps and Cowork.

Runs next to the vault server, behind a reverse proxy that terminates TLS. It talks to the vault
over loopback, so the vault's API key never leaves the machine; clients sign in with OAuth instead.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx
from mcp.server.auth.settings import AuthSettings
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .client import VaultClient, VaultConfig, VaultError
from .oauth import SCOPE, GrantStore, OAuthServer
from .server import build_server

MIN_PASSWORD = 16
MIN_SECRET = 32


@dataclass(frozen=True)
class RemoteConfig:
    vault: VaultConfig
    public_url: str
    password: str
    token_secret: str
    state_path: str
    port: int

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> RemoteConfig:
        """Read the settings. Raises VaultError naming what is wrong, never a value."""
        public_url = env.get("AMPERSTAND_MCP_PUBLIC_URL", "").strip().rstrip("/")
        password = env.get("AMPERSTAND_MCP_PASSWORD", "").strip()
        token_secret = env.get("AMPERSTAND_MCP_TOKEN_SECRET", "").strip()
        problems = []
        u = urlsplit(public_url)
        local = u.scheme == "http" and u.hostname in ("localhost", "127.0.0.1")
        if not u.hostname or u.path or u.query or not (u.scheme == "https" or local):
            problems.append("AMPERSTAND_MCP_PUBLIC_URL must be the public address, like https://vault.example.com")
        if len(password) < MIN_PASSWORD:
            problems.append(f"AMPERSTAND_MCP_PASSWORD must have at least {MIN_PASSWORD} characters")
        if len(token_secret) < MIN_SECRET:
            problems.append(f"AMPERSTAND_MCP_TOKEN_SECRET must have at least {MIN_SECRET} characters")
        if problems:
            raise VaultError("; ".join(problems))
        # Servers set up before the project's rename in June 2026 may still use the old variable name.
        defaults = {"AMPERSTAND_URL": "http://127.0.0.1:8765", "AMPERSTAND_API_KEY": env.get("AMPERSAND_API_KEY", "")}
        base = VaultConfig.from_env({**defaults, **env})
        return cls(
            vault=VaultConfig(base.base_url, base.api_key, public_url),
            public_url=public_url,
            password=password,
            token_secret=token_secret,
            state_path=env.get("AMPERSTAND_MCP_STATE", "").strip() or "grants.db",
            port=int(env.get("AMPERSTAND_MCP_PORT", "").strip() or 8766),
        )


def build_app(
    config: RemoteConfig,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    login_delay: float = 1.0,
) -> Starlette:
    oauth = OAuthServer(
        base_url=config.public_url,
        password=config.password,
        token_secret=config.token_secret,
        store=GrantStore(config.state_path),
        login_delay=login_delay,
    )
    mcp = build_server(
        VaultClient(config.vault, transport=transport),
        token_verifier=oauth,
        auth=AuthSettings(
            issuer_url=config.public_url,
            resource_server_url=oauth.resource,
            required_scopes=[SCOPE],
            scopes_supported=[SCOPE],
            validate_token_resource=True,
        ),
    )
    app = mcp.streamable_http_app(
        stateless_http=True,
        transport_security=TransportSecuritySettings(
            allowed_hosts=[urlsplit(config.public_url).netloc],
            allowed_origins=[config.public_url, "https://claude.ai", "https://claude.com"],
        ),
    )

    async def health(_: Request) -> Response:
        return JSONResponse({"status": "ok"})

    # First, so that they win over the SDK's own metadata route.
    app.router.routes[:0] = [*oauth.routes(), Route("/mcp/health", health, methods=["GET"])]
    return app


def main() -> None:
    import uvicorn

    # httpx logs request URLs at INFO, which would put search activity in the journal.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        config = RemoteConfig.from_env(os.environ)
    except VaultError as exc:
        print(f"amperstand-mcp-remote: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    # No access log: OAuth requests carry codes in the query string.
    uvicorn.run(build_app(config), host="127.0.0.1", port=config.port, access_log=False)


if __name__ == "__main__":
    main()
