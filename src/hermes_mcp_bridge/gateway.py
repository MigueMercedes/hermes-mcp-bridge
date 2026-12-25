"""Client of the local Hermes gateway (the default profile's own agent), over its WebSocket (`hermes-gateway-v1`).

One turn = one connection: `hermes gateway attach --json` gives the loopback URL and a single-use ticket; then
`session.create` (first turn of a conversation) or `session.resume`, `prompt.submit`, and `prompt.receipt` until the
admission is terminal. The session is a normal one of the default profile: you see it in Hermes Desktop and can write
in it.

What this client never does: start or restart the gateway (`attach` runs without `--start`), answer an approval
request (a question Hermes asks stays open for you, or times out and is refused), or send `finite` / `unattended`
(those would let `approvals.single_query_mode` / `unattended_mode` auto-approve). Protocol checked against Hermes
1.0.6 on 2026-12-18.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

PROTOCOL = "hermes-gateway-v1"
LOOPBACK_WS = re.compile(r"^ws://(127\.0\.0\.1|localhost|\[::1\]):\d{2,5}/[A-Za-z0-9._~/-]*$")
RPC_TIMEOUT_S = 30.0
MAX_FRAME_BYTES = 32 * 1024 * 1024      # a resume reply can carry a long transcript; we ask for it without messages
RECONNECTS = 5                          # in a row, while waiting for one turn
SUBMIT_FIELDS = frozenset({"session_id", "text", "submission_id"})   # nothing else is ever sent with a prompt


class GatewayError(Exception):
    """``str(exc)`` is safe for the remote client; ``detail`` is for the local log only."""

    def __init__(self, public: str, detail: str = ""):
        super().__init__(public)
        self.detail = detail or public


class GatewayTimeout(GatewayError):
    pass


class Connection(Protocol):
    def send(self, message: str) -> None: ...
    def recv(self, timeout: float | None = None) -> str | bytes: ...
    def close(self) -> None: ...


Connector = Callable[[], Connection]
UNAVAILABLE = "Hermes is not available right now (its local gateway does not answer)."


def child_env(base: dict[str, str] | None = None) -> dict[str, str]:
    """Only what a local command needs to start: none of the server's secrets (OAuth, signing keys) is inherited."""
    base = os.environ if base is None else base
    keep = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "HERMES_HOME", "XDG_RUNTIME_DIR",
            "DBUS_SESSION_BUS_ADDRESS")
    return {k: base[k] for k in keep if base.get(k)}


def attach_argv(hermes_bin: str) -> list[str]:
    """No `--start` / `--recover`: a gateway that is down stays down; the tool answers that Hermes is unavailable."""
    return [hermes_bin, "gateway", "attach", "--json"]


def attach(hermes_bin: str, runner: Callable[..., Any] = subprocess.run) -> tuple[str, list[str]]:
    """(url, subprotocols) of the running gateway. The ticket inside `subprotocols` is a 30-second single-use
    credential: it is never logged or put in an error."""
    try:
        proc = runner(attach_argv(hermes_bin), capture_output=True, text=True, timeout=30, env=child_env(), shell=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GatewayError(UNAVAILABLE, f"gateway attach: {type(exc).__name__}") from None
    try:
        data = json.loads(proc.stdout or "")
    except ValueError:
        data = None
    if proc.returncode != 0 or not isinstance(data, dict) or data.get("state") != "ready":
        state = data.get("state") if isinstance(data, dict) else None
        raise GatewayError(UNAVAILABLE, f"gateway attach: exit {proc.returncode}, state {state!r}")
    url, protocols = data.get("url"), data.get("protocols")
    if (not isinstance(url, str) or not LOOPBACK_WS.match(url) or not isinstance(protocols, list) or PROTOCOL not in protocols
            or not all(isinstance(p, str) for p in protocols)):
        raise GatewayError(UNAVAILABLE, "gateway attach: unexpected url or protocols")
    return url, protocols


def default_connector(hermes_bin: str) -> Connector:
    def connect() -> Connection:
        from websockets.sync.client import connect as ws_connect

        url, protocols = attach(hermes_bin)
        try:
            return ws_connect(url, subprotocols=protocols, max_size=MAX_FRAME_BYTES, open_timeout=15, legacy=True)   # type: ignore[arg-type]
        except Exception as exc:   # noqa: BLE001 - any dial failure is "Hermes unavailable"
            raise GatewayError(UNAVAILABLE, f"gateway connect: {type(exc).__name__}") from None
    return connect


@dataclass(frozen=True)
class TurnResult:
    session_id: str
    text: str
    first_turn: bool


class _Rpc:
    """JSON-RPC over one connection. Frames that are not the awaited reply (events, questions the gateway asks a
    viewer) are dropped, except the `message.complete` of the admission we wait for, which only speeds up the poll."""

    def __init__(self, conn: Connection):
        self.conn, self.rid = conn, 0

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:   # noqa: BLE001
            pass

    def _frames(self, timeout: float) -> list[dict]:
        raw = self.conn.recv(timeout=timeout)
        text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
        out = []
        for line in text.splitlines():
            try:
                frame = json.loads(line)
            except ValueError:
                continue
            if isinstance(frame, dict):
                out.append(frame)
        return out

    def call(self, method: str, params: dict) -> dict:
        self.rid += 1
        rid = self.rid
        self.conn.send(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}, ensure_ascii=False))
        deadline = time.monotonic() + RPC_TIMEOUT_S
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(method)
            for frame in self._frames(remaining):
                if frame.get("id") == rid and "method" not in frame:
                    if frame.get("error"):
                        error = frame["error"] if isinstance(frame["error"], dict) else {}
                        data = error.get("data") if isinstance(error.get("data"), dict) else {}
                        raise RpcRefused(method, str(data.get("reason") or error.get("message") or "error")[:80])
                    result = frame.get("result")
                    return result if isinstance(result, dict) else {}

    def wait(self, seconds: float, admission_id: str) -> None:
        """Sleep on the socket: returns early when the gateway announces the end of our admission."""
        deadline = time.monotonic() + seconds
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                frames = self._frames(remaining)
            except TimeoutError:
                return
            for frame in frames:
                params = frame.get("params") if isinstance(frame.get("params"), dict) else {}
                if params.get("type") == "message.complete" and params.get("admission_id") == admission_id:
                    return


class RpcRefused(Exception):
    def __init__(self, method: str, reason: str):
        super().__init__(f"{method}: {reason}")
        self.method, self.reason = method, reason


def run_turn(connector: Connector, *, session_id: str | None, title: str, request_id: str, cwd: str,
             text_for: Callable[[bool], str], submission_id: str, timeout_s: float, poll_s: float = 2.0,
             on_session: Callable[[str], None] | None = None) -> TurnResult:
    """Deliver one message to the conversation's gateway session and return the final assistant text of that turn.

    ``session_id`` None (or a session that no longer exists) creates the session, titled ``title``; ``request_id``
    makes that creation idempotent. ``text_for(first_turn)`` builds the message once we know whether the session
    is empty, so the instructions header goes exactly on its first turn. ``on_session`` is called before the
    prompt is submitted. Raises GatewayError / GatewayTimeout with a message the remote client may read."""
    deadline = time.monotonic() + timeout_s
    rpc: _Rpc | None = None
    admission_id: str | None = None
    try:
        rpc = _Rpc(connector())
        try:
            snapshot = _open(rpc, session_id, title, request_id, cwd)
            sid = snapshot.get("session_id")
            if not isinstance(sid, str) or not sid:
                raise GatewayError("Hermes could not open the session of this conversation.", "open: no session_id in reply")
            if on_session:
                on_session(sid)
            first = not snapshot.get("message_count")
            submit = {"session_id": sid, "text": text_for(first), "submission_id": submission_id}
            assert set(submit) == SUBMIT_FIELDS
            admission_id = rpc.call("prompt.submit", submit).get("admission_id")
            if not isinstance(admission_id, str) or not admission_id:
                raise GatewayError("Hermes did not accept the message.", "submit: no admission_id in reply")
        except RpcRefused as exc:
            raise GatewayError("Hermes did not accept the message (local failure; the owner can see the detail in bridge.log).", str(exc)) from None
        except (TimeoutError, OSError) as exc:
            raise GatewayError(UNAVAILABLE, f"open/submit: {type(exc).__name__}") from None
        except GatewayError:
            raise
        except Exception as exc:   # noqa: BLE001 - websockets' ConnectionClosed and friends
            raise GatewayError(UNAVAILABLE, f"open/submit: {type(exc).__name__}") from None

        failures = 0
        while True:
            if time.monotonic() >= deadline:
                _cancel(rpc, connector, sid, admission_id)
                raise GatewayTimeout(f"Hermes took longer than {int(timeout_s // 60)} minutes and the turn was cancelled.",
                                     f"timeout after {timeout_s:.0f}s, admission cancelled")
            try:
                if rpc is None:
                    try:
                        rpc = _Rpc(connector())
                    except GatewayError as exc:   # `attach` failed for a moment: one more drop, not the end of the turn
                        raise ConnectionError(exc.detail) from None
                    try:   # stay attached as a viewer; a receipt alone does not need it
                        rpc.call("session.resume", {"session_id": sid, "omit_messages": True})
                    except RpcRefused:
                        pass
                receipt = rpc.call("prompt.receipt", {"session_id": sid, "admission_id": admission_id, "include_result": True})
                failures = 0
                if receipt.get("status") == "terminal":
                    return TurnResult(sid, _final_text(receipt), first)
                if receipt.get("status") not in ("queued", "started"):
                    raise GatewayError("Hermes lost this turn (it restarted midway). Send the message again.",
                                       f"receipt status {str(receipt.get('status'))[:40]!r}")
                rpc.wait(min(poll_s, max(0.05, deadline - time.monotonic())), admission_id)
            except GatewayError:
                raise
            except RpcRefused as exc:
                raise GatewayError("Hermes could not answer (local failure; the owner can see the detail in bridge.log).", str(exc)) from None
            except Exception as exc:   # noqa: BLE001 - the socket dropped: the admission is durable, dial again
                failures += 1
                if rpc is not None:
                    rpc.close()
                rpc = None
                if failures > RECONNECTS:
                    raise GatewayError(UNAVAILABLE, f"lost the gateway while waiting: {type(exc).__name__}") from None
                time.sleep(min(poll_s, 2.0))
    finally:
        if rpc is not None:
            rpc.close()


def _open(rpc: _Rpc, session_id: str | None, title: str, request_id: str, cwd: str) -> dict:
    if session_id:
        try:
            return rpc.call("session.resume", {"session_id": session_id, "omit_messages": True})
        except RpcRefused as exc:
            if exc.reason != "not_found":   # deleted by the owner: the conversation continues in a new session
                raise
    return rpc.call("session.create", {"cwd": cwd, "title": title, "request_id": request_id})


def _final_text(receipt: dict) -> str:
    result = receipt.get("result") if isinstance(receipt.get("result"), dict) else {}
    text = result.get("final_response")
    if receipt.get("outcome") != "completed" or not isinstance(text, str) or not text.strip():
        reason = "interrupted" if result.get("interrupted") or receipt.get("outcome") == "interrupted" else str(receipt.get("outcome"))[:40]
        if reason == "interrupted":
            raise GatewayError("Hermes's turn was interrupted before it answered (the owner may have stepped in).", "turn interrupted")
        raise GatewayError("Hermes could not answer (local failure; the owner can see the detail in bridge.log).", f"turn outcome {reason!r}")
    return text


def _cancel(rpc: _Rpc | None, connector: Connector, sid: str, admission_id: str) -> None:
    """Best effort: a turn that ran past the limit is retired (a started one is interrupted) so it does not keep
    working with nobody waiting for it."""
    try:
        own = rpc is None
        rpc = rpc or _Rpc(connector())
        try:
            rpc.call("prompt.cancel", {"session_id": sid, "admission_id": admission_id})
        finally:
            if own:
                rpc.close()
    except Exception:   # noqa: BLE001
        pass
