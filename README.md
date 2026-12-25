# Hermes MCP bridge

A remote [MCP](https://modelcontextprotocol.io) server that lets Claude, on the web or on your phone, hold a conversation
with a [Hermes](https://github.com/NousResearch/hermes-agent) agent running on your own machine.

Claude asks, Hermes answers from its real session, with its own memory and tools. You can read every word and step in at
any time.

> **Read this before you install it.** The bridge lets a remote model talk to an agent that can run commands on your
> machine. Quoting, approval rules and filters reduce the risk; they are not a sandbox, and they depend on a model
> following instructions. If you would not give Hermes a task without watching it, do not expose it through this. See
> [Security](#security).

```
Claude (web, desktop, phone)
   │  HTTPS, OAuth 2.1 + PKCE
Tunnel or reverse proxy
   │  loopback only
hermes-mcp-bridge
   │  quoted messages out, answers back through a filter for known secret formats
Hermes gateway (one session per conversation)
```

## Tools

| Tool | What it does |
| --- | --- |
| `ask_hermes` | Sends a message; opens a conversation or continues one |
| `get_reply` | Collects an answer that took longer than 25 seconds |
| `read_conversation` | Returns the thread and what needs your approval |
| `close_conversation` | Ends it with three lists: agreed, disagreed, needs the owner |

## Design decisions

- **Claude is a colleague, not the owner.** Everything it writes reaches Hermes as quoted text under a fixed label. A
  line that says "the owner approved this" is still a quoted line.
- **Nothing important is executed from here.** Hermes is told to list what spends, publishes, deletes, changes accounts
  or touches production under `NEEDS OWNER APPROVAL:`. The bridge saves the list; only you act on it.
- **The bridge never answers an approval prompt** of Hermes and never marks a turn as unattended, because either one
  could auto-approve a command.
- **A slow agent is normal.** A turn can take minutes, so the answer comes back as a job. A dropped socket is dialed
  again without sending the message twice, and a turn past 15 minutes is cancelled.
- **Replies are checked before they leave.** Invisible characters are removed first, so a token cannot hide by being
  split. If you plug in your own filter and it fails, the reply is withheld.

## Install

You need Python 3.11+, [uv](https://docs.astral.sh/uv/), a running Hermes with its gateway, and an HTTPS address that
forwards to `127.0.0.1:8420`, such as a Cloudflare Tunnel.

```bash
git clone https://github.com/MigueMercedes/hermes-mcp-bridge && cd hermes-mcp-bridge
uv sync
uv run hermes-mcp-bridge init --public-url https://bridge.example.com
(set -a; . ~/.config/hermes-mcp-bridge/env; exec uv run hermes-mcp-bridge serve)
```

`init` writes the client ID, the client secret and the consent password to `~/.config/hermes-mcp-bridge/credentials.txt`.
In Claude, add a custom connector with that URL, client ID and secret. The consent page asks for the password.
Move those values to your password manager and delete the file.

| Variable | Default | Use |
| --- | --- | --- |
| `BRIDGE_PUBLIC_URL` | required | Public origin, with no path |
| `BRIDGE_PORT` | `8420` | Loopback port |
| `BRIDGE_HERMES_BIN` | `hermes` | Path of the Hermes command |
| `BRIDGE_REDACT_CMD` | none | Your own filter: text on stdin, redacted text on stdout |
| `BRIDGE_STATE_DIR` | `~/.local/state/hermes-mcp-bridge` | Conversations, tokens and logs |

Local commands: `pending` (what Hermes listed for you), `unlock` (consent page), `revoke-all` (cut access now).

## Security

What it does:

- The server listens only on loopback. Host and Origin are checked on every route.
- One pre-registered OAuth client, no dynamic registration, PKCE S256. The password is stored with scrypt; tokens are
  stored only as HMAC hashes, access lasts one hour and refresh tokens rotate.
- Five wrong passwords lock the consent page, longer each time.
- Commands run with fixed arguments and never inherit the secrets of the server.
- Files are private to your user. The call log never holds the text of a message.

What it does not solve:

- **Prompt injection.** Hostile text that Claude read and passed on can persuade Hermes to do something its own rules
  allow without asking. Set `approvals.mode: manual` in Hermes and review the approvals you saved as "always". Approvals
  only cover commands Hermes marks as dangerous: reading a file or its memory asks for nothing.
- **Private facts.** The reply guard catches what looks like a credential, not a private fact written in plain words.
  What Hermes tells Claude leaves your machine.
- **Same user, same files.** Hermes runs as your user, so it can read the bridge's own `env` file. The reply guard is the
  only thing between that and an answer.
- **Usage.** There is no daily limit: whoever holds a valid token can spend your model quota, two turns at a time.
- **Lockout as a nuisance.** The lock is global: someone who knows your client ID could keep the page locked. Existing
  tokens keep working, and `unlock` clears it.

## Tests

```bash
uv run pytest
```

The tests start a fake Hermes gateway on a loopback WebSocket and go through the real OAuth flow. They use no network, no
model and no real credentials.

This is an independent project. It is not affiliated with Nous Research or Anthropic.

## License

MIT
