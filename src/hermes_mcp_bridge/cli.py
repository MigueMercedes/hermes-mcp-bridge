"""`hermes-mcp-bridge`: the server and the local commands only the owner runs. Unlocking, revoking and reading what needs
approval exist only here: no MCP tool can do any of them."""
from __future__ import annotations

import argparse
import os
import secrets
import sys
from pathlib import Path

from . import bridge, config
from .store import Store


def _fail(text: str, code: int = 1) -> int:
    print(text, file=sys.stderr)
    return code


def _write_new(path: Path, text: str, *, overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | (os.O_TRUNC if overwrite else os.O_EXCL), 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.chmod(path, 0o600)


def cmd_init(args: argparse.Namespace) -> int:
    """Generate every secret into two 0600 files. The screen shows only where they are."""
    from .auth import hash_password

    env_file, cred_file = Path(args.env_file).expanduser(), Path(args.credentials_file).expanduser()
    if (env_file.exists() or cred_file.exists()) and not args.rotate:
        return _fail(f"{env_file if env_file.exists() else cred_file} already exists. Use --rotate for new secrets (it revokes every token).")
    try:
        url = config._origin(args.public_url)
    except config.ConfigError as exc:
        return _fail(str(exc), 2)
    client_id, client_secret, password = "hermes-" + secrets.token_hex(12), secrets.token_urlsafe(32), secrets.token_urlsafe(18)
    values = {"BRIDGE_PUBLIC_URL": url, "BRIDGE_CLIENT_ID": client_id, "BRIDGE_CLIENT_SECRET": client_secret,
              "BRIDGE_PASSWORD_HASH": hash_password(password), "BRIDGE_TOKEN_KEY": secrets.token_urlsafe(48)}
    _write_new(env_file, "".join(f"{k}={v}\n" for k, v in values.items()), overwrite=args.rotate)
    _write_new(cred_file, "Hermes MCP bridge credentials. Move them to your password manager and delete this file.\n\n"
               f"Connector URL: {url}{config.MCP_PATH}\nOAuth Client ID: {client_id}\nOAuth Client Secret: {client_secret}\n"
               f"Consent page password: {password}\n", overwrite=args.rotate)
    if args.rotate:
        Store(config.state_dir()).revoke_all()
    print(f"Server environment: {env_file} (0600)\nWhat you paste in Claude: {cred_file} (0600)")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from . import server

    try:
        settings = config.load_settings()
    except config.ConfigError as exc:
        return _fail(f"Not starting: {exc}", 2)
    print(f"Listening on http://{config.BIND_HOST}:{settings.port}{config.MCP_PATH} (public: {settings.resource_url})")
    server.serve(settings)
    return 0


def cmd_pending(args: argparse.Namespace) -> int:
    convs = bridge.Conversations(config.state_dir() / "conversations")
    listed = [c for c in convs.all() if c["needs_owner_approval"]]
    for conv in listed:
        print(f"{conv['id']}  {conv['state']}  {convs.folder(conv['id'])}")
        print(bridge.quoted("\n".join(p["text"] for p in conv["needs_owner_approval"])))
    if not listed:
        print("Nothing needs your approval.")
    return 0


def cmd_revoke_all(args: argparse.Namespace) -> int:
    print(f"{Store(config.state_dir()).revoke_all()} token(s) revoked. Claude has to connect again.")
    return 0


def cmd_unlock(args: argparse.Namespace) -> int:
    Store(config.state_dir()).kv_set("lockout", {"failures": 0, "locked_until": 0})
    print("Consent page unlocked.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hermes-mcp-bridge", description="Remote MCP server that lets Claude talk with your Hermes agent.")
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="create the client, the password and the keys")
    init.add_argument("--public-url", required=True, help="public origin of your tunnel, e.g. https://bridge.example.com")
    init.add_argument("--env-file", default="~/.config/hermes-mcp-bridge/env")
    init.add_argument("--credentials-file", default="~/.config/hermes-mcp-bridge/credentials.txt")
    init.add_argument("--rotate", action="store_true", help="replace the existing secrets and revoke every token")
    init.set_defaults(func=cmd_init)
    for name, func, text in (("serve", cmd_serve, "start the server on 127.0.0.1"),
                             ("pending", cmd_pending, "what Hermes listed for your approval, as quoted text"),
                             ("revoke-all", cmd_revoke_all, "revoke every access and refresh token"),
                             ("unlock", cmd_unlock, "clear the lock of the consent page")):
        sub.add_parser(name, help=text).set_defaults(func=func)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
