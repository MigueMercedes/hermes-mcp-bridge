"""Settings of the bridge. Everything comes from the environment; secrets are never printed, logged or written here."""
from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

BIND_HOST = "127.0.0.1"   # never configurable: a tunnel or reverse proxy reaches the server on loopback
DEFAULT_PORT = 8420
MCP_PATH = "/mcp"
SCOPE = "hermes"
CLAUDE_REDIRECT_URIS = ("https://claude.ai/api/mcp/auth_callback", "https://claude.com/api/mcp/auth_callback")
CLAUDE_ORIGINS = ("https://claude.ai", "https://claude.com")
LOOPBACK_REDIRECT = re.compile(r"^http://(127\.0\.0\.1|localhost):\d{2,5}/[A-Za-z0-9._~/-]*$")

ACCESS_TOKEN_TTL_S = 3600
REFRESH_TOKEN_TTL_S = 30 * 24 * 3600
AUTH_CODE_TTL_S = 300
CONSENT_TTL_S = 600
LOCKOUT_AFTER = 5            # failed passwords in a row before the consent page locks
LOCKOUT_BASE_S = 15 * 60     # first lock; doubles with every further failure
LOCKOUT_MAX_S = 24 * 3600

MESSAGE_MAX_CHARS = 8000     # one message or one proposed conclusion
TOPIC_MAX_CHARS = 80
MAX_CONCURRENT_TURNS = 2     # conversations waiting for Hermes at the same time
SYNC_WAIT_S = 25.0           # a slower answer comes back as a job id
TURN_TIMEOUT_S = 15 * 60     # hard limit of one turn; then it is cancelled

SECRET_VARS = ("BRIDGE_CLIENT_ID", "BRIDGE_CLIENT_SECRET", "BRIDGE_PASSWORD_HASH", "BRIDGE_TOKEN_KEY")
MIN_KEY_CHARS = 32


class ConfigError(RuntimeError):
    pass


def state_dir(env: dict[str, str] | None = None) -> Path:
    env = os.environ if env is None else env
    return Path(env.get("BRIDGE_STATE_DIR") or Path.home() / ".local/state/hermes-mcp-bridge").expanduser()


def ensure_private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


@dataclass(frozen=True)
class Secrets:
    client_id: str
    client_secret: str = field(repr=False)
    password_hash: str = field(repr=False)
    token_key: bytes = field(repr=False)


@dataclass(frozen=True)
class Settings:
    public_url: str
    port: int
    state_dir: Path
    secrets: Secrets = field(repr=False)
    hermes_bin: str = "hermes"
    redact_cmd: tuple[str, ...] = ()
    extra_redirect_uris: tuple[str, ...] = ()
    turn_timeout_s: float = TURN_TIMEOUT_S
    sync_wait_s: float = SYNC_WAIT_S
    poll_s: float = 2.0

    @property
    def conversations_dir(self) -> Path:
        return self.state_dir / "conversations"

    @property
    def workdir(self) -> Path:
        """Where the Hermes sessions open: an empty folder, not your home."""
        return self.state_dir / "workspace"

    @property
    def resource_url(self) -> str:
        return self.public_url + MCP_PATH

    @property
    def redirect_uris(self) -> tuple[str, ...]:
        return CLAUDE_REDIRECT_URIS + self.extra_redirect_uris

    @property
    def allowed_hosts(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((urlparse(self.public_url).netloc, f"127.0.0.1:{self.port}", f"localhost:{self.port}")))

    @property
    def allowed_origins(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((self.public_url, *CLAUDE_ORIGINS, f"http://127.0.0.1:{self.port}", f"http://localhost:{self.port}")))


def _origin(raw: str) -> str:
    url = raw.strip().rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme not in ("https", "http") or not parsed.netloc or parsed.path or parsed.query or parsed.fragment:
        raise ConfigError("BRIDGE_PUBLIC_URL must be an origin with no path, e.g. https://bridge.example.com")
    if parsed.scheme == "http" and parsed.hostname not in ("127.0.0.1", "localhost"):
        raise ConfigError("BRIDGE_PUBLIC_URL can only be http:// on 127.0.0.1 or localhost (local tests).")
    return url


def load_secrets(env: dict[str, str]) -> Secrets:
    missing = [name for name in SECRET_VARS if not (env.get(name) or "").strip()]
    if missing:
        raise ConfigError("Missing variables: " + ", ".join(missing) + ". Create them with `hermes-mcp-bridge init`.")
    for name in ("BRIDGE_CLIENT_SECRET", "BRIDGE_TOKEN_KEY"):
        if len(env[name].strip()) < MIN_KEY_CHARS:
            raise ConfigError(f"{name} is too short (minimum {MIN_KEY_CHARS} characters).")
    if not env["BRIDGE_PASSWORD_HASH"].startswith("scrypt:"):
        raise ConfigError("BRIDGE_PASSWORD_HASH does not have the scrypt:… format that `hermes-mcp-bridge init` writes.")
    return Secrets(client_id=env["BRIDGE_CLIENT_ID"].strip(), client_secret=env["BRIDGE_CLIENT_SECRET"].strip(),
                   password_hash=env["BRIDGE_PASSWORD_HASH"].strip(), token_key=env["BRIDGE_TOKEN_KEY"].strip().encode())


def load_settings(env: dict[str, str] | None = None) -> Settings:
    env = dict(os.environ) if env is None else env
    if not (env.get("BRIDGE_PUBLIC_URL") or "").strip():
        raise ConfigError("Missing BRIDGE_PUBLIC_URL, the public origin of your tunnel, e.g. https://bridge.example.com")
    try:
        port = int(env.get("BRIDGE_PORT") or DEFAULT_PORT)
    except ValueError:
        raise ConfigError("BRIDGE_PORT must be a number.") from None
    extra = tuple(u.strip() for u in (env.get("BRIDGE_EXTRA_REDIRECT_URIS") or "").split(",") if u.strip())
    for uri in extra:   # only loopback callbacks (a local MCP client or the Inspector); never another public site
        if not LOOPBACK_REDIRECT.match(uri):
            raise ConfigError("BRIDGE_EXTRA_REDIRECT_URIS only accepts http://127.0.0.1:<port>/… or http://localhost:<port>/…")
    return Settings(public_url=_origin(env["BRIDGE_PUBLIC_URL"]), port=port, state_dir=state_dir(env), secrets=load_secrets(env),
                    hermes_bin=env.get("BRIDGE_HERMES_BIN") or "hermes", redact_cmd=tuple(shlex.split(env.get("BRIDGE_REDACT_CMD") or "")),
                    extra_redirect_uris=extra)
