"""OAuth 2.1 authorization server for the single pre-registered client (claude.ai), on top of the MCP SDK's auth routes.

The SDK does the protocol (metadata, /authorize parsing, redirect-URI allow-list, /token with PKCE S256, client secret
check, 401 + WWW-Authenticate). This module adds what is ours: the consent page that asks for the owner's password (scrypt,
lockout), opaque tokens stored only as HMAC hashes, refresh rotation and the HTTP guards (Host/Origin, Basic -> form).
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import hmac
import html
import secrets
import time
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import parse_qsl, unquote, urlencode, urlparse

import anyio
from mcp.server.auth.provider import (AccessToken, AuthorizationCode, AuthorizationParams, AuthorizeError, RefreshToken,
                                      TokenError, construct_redirect_uri)
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from pydantic import AnyUrl
from starlette.requests import Request
from starlette.responses import HTMLResponse, RedirectResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from . import config
from .store import Store

SUBJECT = "owner"
CONSENT_PATH = "/consent"
MAX_PASSWORD_CHARS = 200
MAX_PENDING_CONSENTS = 50
SCRYPT_N, SCRYPT_R, SCRYPT_P, SCRYPT_LEN = 2 ** 15, 8, 1, 32
SCRYPT_MAXMEM = 128 * 1024 * 1024


# ---------------------------------------------------------------- password

def hash_password(password: str, *, n: int = SCRYPT_N) -> str:
    """`scrypt:<n>:<r>:<p>:<salt hex>:<hash hex>`; only [a-z0-9:] so no env-file parser can mangle it."""
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=n, r=SCRYPT_R, p=SCRYPT_P, dklen=SCRYPT_LEN, maxmem=SCRYPT_MAXMEM)
    return ":".join(("scrypt", str(n), str(SCRYPT_R), str(SCRYPT_P), salt.hex(), digest.hex()))


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt_hex, digest_hex = stored.split(":")
        if scheme != "scrypt":
            return False
        salt, expected = bytes.fromhex(salt_hex), bytes.fromhex(digest_hex)
        digest = hashlib.scrypt(password.encode(), salt=salt, n=int(n), r=int(r), p=int(p), dklen=len(expected), maxmem=SCRYPT_MAXMEM)
    except ValueError:
        return False
    return hmac.compare_digest(digest, expected)


# ---------------------------------------------------------------- lockout

class Lockout:
    """Consecutive failed passwords, kept in the store so a restart does not reset them. After LOCKOUT_AFTER failures the
    page locks for LOCKOUT_BASE_S; every further failure doubles the lock (cap LOCKOUT_MAX_S). A correct password or
    `hermes-mcp-bridge unlock` clears it."""

    KEY = "lockout"

    def __init__(self, store: Store, clock: Callable[[], float] = time.time):
        self.store, self.clock = store, clock

    def state(self) -> dict:
        return self.store.kv_get(self.KEY, {"failures": 0, "locked_until": 0})

    def locked_for(self) -> int:
        return max(0, int(self.state()["locked_until"] - self.clock()))

    def fail(self) -> int:
        state = self.state()
        state["failures"] += 1
        over = state["failures"] - config.LOCKOUT_AFTER
        if over >= 0:
            state["locked_until"] = self.clock() + min(config.LOCKOUT_BASE_S * (2 ** over), config.LOCKOUT_MAX_S)
        self.store.kv_set(self.KEY, state)
        return state["failures"]

    def reset(self) -> None:
        self.store.kv_set(self.KEY, {"failures": 0, "locked_until": 0})


# ---------------------------------------------------------------- provider

@dataclass
class PendingConsent:
    client_id: str
    params: AuthorizationParams
    expires_at: float


def _same_resource(a: str, b: str) -> bool:
    return a.rstrip("/").lower() == b.rstrip("/").lower()


class BridgeProvider:
    """The SDK's OAuthAuthorizationServerProvider for one static confidential client. No dynamic registration."""

    def __init__(self, settings: config.Settings, store: Store, clock: Callable[[], float] = time.time):
        self.settings, self.store, self.clock = settings, store, clock
        self.lockout = Lockout(store, clock)
        self._consents: dict[str, PendingConsent] = {}
        self._codes: dict[str, AuthorizationCode] = {}
        self._password_gate = asyncio.Lock()   # one password check at a time: parallel guesses cannot outrun the lockout
        s = settings.secrets
        self.client = OAuthClientInformationFull(
            client_id=s.client_id, client_secret=s.client_secret, client_name="Claude (claude.ai)",
            redirect_uris=[AnyUrl(u) for u in settings.redirect_uris], token_endpoint_auth_method="client_secret_post",
            grant_types=["authorization_code", "refresh_token"], response_types=["code"], scope=config.SCOPE)

    # -- clients
    async def get_client(self, client_id: str) -> OAuthClientInformationFull | None:
        return self.client if hmac.compare_digest(client_id.encode(), self.client.client_id.encode()) else None

    async def register_client(self, client_info: OAuthClientInformationFull) -> None:
        raise NotImplementedError("dynamic client registration is disabled")

    # -- authorization
    async def authorize(self, client: OAuthClientInformationFull, params: AuthorizationParams) -> str:
        if params.resource is not None and not _same_resource(params.resource, self.settings.resource_url):
            raise AuthorizeError("invalid_target", "resource is not this MCP server")
        now = self.clock()
        self._consents = {k: v for k, v in self._consents.items() if v.expires_at > now}
        while len(self._consents) >= MAX_PENDING_CONSENTS:
            self._consents.pop(next(iter(self._consents)))
        txn = secrets.token_urlsafe(32)
        self._consents[txn] = PendingConsent(client.client_id, params, now + config.CONSENT_TTL_S)
        return f"{CONSENT_PATH}?{urlencode({'txn': txn})}"

    def pending(self, txn: str) -> PendingConsent | None:
        consent = self._consents.get(txn)
        if consent is None or consent.expires_at <= self.clock():
            self._consents.pop(txn, None)
            return None
        return consent

    def finish_consent(self, txn: str, *, approved: bool) -> str | None:
        """Close the consent and return the URL to send the browser back to the client (code or access_denied); None when
        the consent was already used (double submit)."""
        consent = self._consents.pop(txn, None)
        if consent is None:
            return None
        params = consent.params
        if not approved:
            return construct_redirect_uri(str(params.redirect_uri), error="access_denied", error_description="The owner denied the request", state=params.state)
        code = secrets.token_urlsafe(32)
        now = self.clock()
        self._codes = {k: v for k, v in self._codes.items() if v.expires_at > now}
        self._codes[code] = AuthorizationCode(
            code=code, scopes=params.scopes or [config.SCOPE], expires_at=now + config.AUTH_CODE_TTL_S, client_id=consent.client_id,
            code_challenge=params.code_challenge, redirect_uri=params.redirect_uri,
            redirect_uri_provided_explicitly=params.redirect_uri_provided_explicitly, resource=self.settings.resource_url, subject=SUBJECT)
        return construct_redirect_uri(str(params.redirect_uri), code=code, state=params.state)

    async def check_password(self, password: str) -> tuple[bool, int]:
        """(ok, seconds locked). Serialised; a locked page never evaluates the password."""
        async with self._password_gate:
            locked = self.lockout.locked_for()
            if locked:
                return False, locked
            ok = len(password) <= MAX_PASSWORD_CHARS and await anyio.to_thread.run_sync(verify_password, password, self.settings.secrets.password_hash)
            if ok:
                self.lockout.reset()
                return True, 0
            self.lockout.fail()
            return False, self.lockout.locked_for()

    # -- tokens
    def _issue(self, client_id: str, scopes: list[str], resource: str | None) -> OAuthToken:
        key, now = self.settings.secrets.token_key, int(self.clock())
        family = secrets.token_hex(8)
        access, refresh = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        self.store.save_token(key=key, token=access, kind="access", client_id=client_id, scopes=scopes, resource=resource,
                              expires_at=now + config.ACCESS_TOKEN_TTL_S, family=family)
        self.store.save_token(key=key, token=refresh, kind="refresh", client_id=client_id, scopes=scopes, resource=resource,
                              expires_at=now + config.REFRESH_TOKEN_TTL_S, family=family)
        return OAuthToken(access_token=access, token_type="Bearer", expires_in=config.ACCESS_TOKEN_TTL_S, scope=" ".join(scopes), refresh_token=refresh)

    async def load_authorization_code(self, client: OAuthClientInformationFull, authorization_code: str) -> AuthorizationCode | None:
        return self._codes.get(authorization_code)

    async def exchange_authorization_code(self, client: OAuthClientInformationFull, authorization_code: AuthorizationCode) -> OAuthToken:
        if self._codes.pop(authorization_code.code, None) is None:   # single use
            raise TokenError("invalid_grant", "authorization code does not exist")
        return self._issue(authorization_code.client_id, authorization_code.scopes, authorization_code.resource)

    async def load_refresh_token(self, client: OAuthClientInformationFull, refresh_token: str) -> RefreshToken | None:
        row = self.store.load_token(key=self.settings.secrets.token_key, token=refresh_token, kind="refresh")
        if row is None:
            return None
        return RefreshToken(token=refresh_token, client_id=row["client_id"], scopes=row["scopes"].split(), expires_at=row["expires_at"],
                            resource=row["resource"], subject=SUBJECT)

    async def exchange_refresh_token(self, client: OAuthClientInformationFull, refresh_token: RefreshToken, scopes: list[str]) -> OAuthToken:
        row = self.store.take_refresh(key=self.settings.secrets.token_key, token=refresh_token.token)   # rotation
        if row is None:
            raise TokenError("invalid_grant", "refresh token does not exist")
        return self._issue(row["client_id"], scopes, row["resource"])

    async def load_access_token(self, token: str) -> AccessToken | None:
        row = self.store.load_token(key=self.settings.secrets.token_key, token=token, kind="access")
        if row is None:
            return None
        return AccessToken(token=token, client_id=row["client_id"], scopes=row["scopes"].split(), expires_at=row["expires_at"],
                           resource=row["resource"], subject=SUBJECT)

    async def revoke_token(self, token: AccessToken | RefreshToken) -> None:
        kind = "access" if isinstance(token, AccessToken) else "refresh"
        row = self.store.load_token(key=self.settings.secrets.token_key, token=token.token, kind=kind)
        if row:
            self.store.revoke_family(row["family"])

    async def exchange_identity_assertion(self, client: Any, params: Any) -> OAuthToken:
        raise TokenError("unsupported_grant_type", "The JWT bearer grant is not supported by this authorization server")


# ---------------------------------------------------------------- consent page

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Hermes MCP bridge · Authorize</title>
<style>
body{{font-family:system-ui,sans-serif;background:#f5f4f8;color:#1c1b22;margin:0;display:flex;min-height:100vh;align-items:center;justify-content:center}}
main{{background:#fff;border-radius:14px;padding:28px;max-width:420px;width:calc(100% - 32px);box-shadow:0 6px 28px rgba(0,0,0,.08)}}
h1{{font-size:20px;margin:0 0 8px}} p,li{{font-size:15px;line-height:1.45}} ul{{padding-left:20px}}
label{{display:block;font-weight:600;margin:18px 0 6px}} input{{width:100%;box-sizing:border-box;font-size:16px;padding:10px;border:1px solid #bbb;border-radius:8px}}
.row{{display:flex;gap:10px;margin-top:18px}} button{{flex:1;font-size:16px;padding:11px;border-radius:8px;border:0;cursor:pointer}}
.ok{{background:#6c5ce7;color:#fff}} .no{{background:#e9e7f0;color:#1c1b22}} .err{{background:#fdecec;color:#9b1c1c;padding:10px;border-radius:8px;margin-top:14px}}
</style></head><body><main>
<h1>Connect Claude to your Hermes agent?</h1>
<p><strong>{client}</strong> asks for permission to talk with the Hermes agent on this machine:</p>
<ul><li>send it messages and read its answers</li><li>read and close the conversations opened from Claude</li></ul>
<p>Hermes has tools on this machine. Its own approval rules decide what it does with a message.</p>
{body}
</main></body></html>"""

FORM = """{error}<form method="post" action="/consent" autocomplete="off">
<input type="hidden" name="txn" value="{txn}">
<label for="password">Owner password</label>
<input id="password" name="password" type="password" maxlength="200" required autofocus>
<div class="row"><button class="no" name="action" value="deny" formnovalidate>Deny</button>
<button class="ok" name="action" value="allow">Allow</button></div></form>"""


def _minutes(seconds: int) -> str:
    return f"{max(1, round(seconds / 60))} min"


class ConsentRoutes:
    def __init__(self, provider: BridgeProvider):
        self.provider = provider
        origins = sorted({f"{urlparse(u).scheme}://{urlparse(u).netloc}" for u in provider.settings.redirect_uris})
        # form-action also lists the client callbacks: browsers apply it to the redirect that follows the POST
        self.headers = {
            # same-origin, not no-referrer: with no-referrer Chrome sends `Origin: null` on the consent form POST and
            # HostOriginMiddleware rejects it (403); same-origin still leaks nothing to Claude.
            "Cache-Control": "no-store", "Referrer-Policy": "same-origin", "X-Frame-Options": "DENY", "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; "
                                       "form-action 'self' " + " ".join(origins)}

    def _page(self, body: str, status: int = 200) -> HTMLResponse:
        return HTMLResponse(PAGE.format(client=html.escape(self.provider.client.client_name or "Claude"), body=body), status_code=status, headers=self.headers)

    def _expired(self) -> HTMLResponse:
        return self._page('<p class="err">This request is no longer valid. Go back to Claude and press Connect again.</p>', 400)

    def _form(self, txn: str, error: str = "", status: int = 200) -> HTMLResponse:
        error_html = f'<p class="err">{html.escape(error)}</p>' if error else ""
        return self._page(FORM.format(txn=html.escape(txn, quote=True), error=error_html), status)

    def _back(self, url: str | None) -> Response:
        if url is None:
            return self._expired()
        return RedirectResponse(url, status_code=302, headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"})

    async def get(self, request: Request) -> Response:
        txn = request.query_params.get("txn", "")
        if self.provider.pending(txn) is None:
            return self._expired()
        return self._form(txn)

    async def post(self, request: Request) -> Response:
        form = await request.form()
        txn = str(form.get("txn") or "")
        password = str(form.get("password") or "")
        action = str(form.get("action") or "")
        if self.provider.pending(txn) is None:
            return self._expired()
        if action == "deny":
            return self._back(self.provider.finish_consent(txn, approved=False))
        ok, locked = await self.provider.check_password(password)
        if ok:
            return self._back(self.provider.finish_consent(txn, approved=True))
        if locked:
            return self._form(txn, f"Too many failed attempts. Locked for {_minutes(locked)}; on the machine: hermes-mcp-bridge unlock.", 429)
        return self._form(txn, "Wrong password.", 401)


# ---------------------------------------------------------------- HTTP guards

async def _plain(send: Send, status: int, text: str) -> None:
    body = text.encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"text/plain; charset=utf-8"), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


class HostOriginMiddleware:
    """DNS-rebinding protection for every route (the SDK only guards /mcp): the Host header must be ours and an Origin,
    when a browser sends one, must be ours or Claude's."""

    def __init__(self, app: ASGIApp, *, allowed_hosts: tuple[str, ...], allowed_origins: tuple[str, ...]):
        self.app = app
        self.hosts = {h.lower() for h in allowed_hosts}
        self.origins = {o.lower() for o in allowed_origins}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers") or []}
        if headers.get("host", "").lower() not in self.hosts:
            return await _plain(send, 421, "Invalid Host header")
        origin = headers.get("origin")
        if origin is not None and origin.lower() not in self.origins:
            return await _plain(send, 403, "Invalid Origin header")
        await self.app(scope, receive, send)


class BasicToPostMiddleware:
    """The SDK authenticates a client by ONE registered method; ours is client_secret_post. A client that sends its
    credentials as HTTP Basic (RFC 6749 §2.3.1, also allowed) gets them moved into the form so both ways work."""

    MAX_BODY = 64 * 1024

    def __init__(self, app: ASGIApp, path: str = "/token"):
        self.app, self.path = app, path

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("path") != self.path or scope.get("method") != "POST":
            return await self.app(scope, receive, send)
        raw_headers = list(scope.get("headers") or [])
        auth = next((v.decode("latin-1") for k, v in raw_headers if k.lower() == b"authorization"), "")
        if not auth.lower().startswith("basic "):
            return await self.app(scope, receive, send)
        try:
            client_id, _, client_secret = base64.b64decode(auth[6:], validate=True).decode().partition(":")
        except (ValueError, binascii.Error, UnicodeDecodeError):
            return await _plain(send, 400, "Invalid Basic authentication header")
        body = b""
        while True:
            message = await receive()
            if message["type"] != "http.request":
                return
            body += message.get("body", b"")
            if len(body) > self.MAX_BODY:
                return await _plain(send, 413, "Request body too large")
            if not message.get("more_body"):
                break
        form = [(k, v) for k, v in parse_qsl(body.decode("utf-8", "replace"), keep_blank_values=True) if k not in ("client_id", "client_secret")]
        form += [("client_id", unquote(client_id)), ("client_secret", unquote(client_secret))]
        new_body = urlencode(form).encode()
        headers = [(k, v) for k, v in raw_headers if k.lower() not in (b"authorization", b"content-length")]
        headers.append((b"content-length", str(len(new_body)).encode()))
        sent = False

        async def replay() -> dict:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": new_body, "more_body": False}
            return await receive()

        await self.app({**scope, "headers": headers}, replay, send)
