"""A fake Hermes gateway (a real WebSocket server on loopback) and a client that speaks OAuth and MCP over Starlette's
TestClient. No network, no model, no real secrets."""
from __future__ import annotations

import base64
import hashlib
import json
import secrets
import threading
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from starlette.testclient import TestClient
from websockets.sync.client import connect as ws_connect
from websockets.sync.server import serve as ws_serve

from hermes_mcp_bridge import auth, config, gateway

PUBLIC = "https://bridge.example.com"
PASSWORD = "a-made-up-test-password"
CLIENT_ID = "hermes-test"
CLIENT_SECRET = "s" * 40
REDIRECT = "https://claude.ai/api/mcp/auth_callback"
PASSWORD_HASH = auth.hash_password(PASSWORD, n=2 ** 10)   # cheap scrypt: these tests check the flow, not the cost
REPLY = "I would open with the problem, not with the brand."


def make_settings(tmp_path: Path, **overrides) -> config.Settings:
    values = dict(public_url=PUBLIC, port=8420, state_dir=tmp_path / "state", hermes_bin="/nonexistent/hermes", sync_wait_s=5.0, turn_timeout_s=10.0,
                  poll_s=0.02, secrets=config.Secrets(client_id=CLIENT_ID, client_secret=CLIENT_SECRET, password_hash=PASSWORD_HASH, token_key=b"t" * 40))
    values.update(overrides)
    return config.Settings(**values)


@dataclass
class Session:
    settings: config.Settings
    client: TestClient
    hermes: "FakeGateway"
    _token: str | None = None

    @property
    def service(self):
        return self.client.app.service

    def folder(self, conv_id: str) -> Path:
        return self.service.convs.folder(conv_id)

    # ---- OAuth
    def start_authorize(self, **overrides):
        verifier = secrets.token_urlsafe(40)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
        query = {"response_type": "code", "client_id": CLIENT_ID, "redirect_uri": REDIRECT, "code_challenge": challenge, "code_challenge_method": "S256",
                 "state": "st-1", "scope": config.SCOPE, "resource": self.settings.resource_url, **overrides}
        response = self.client.get("/authorize", params={k: v for k, v in query.items() if v is not None})
        location = response.headers.get("location", "")
        return (parse_qs(urlparse(location).query).get("txn", [""])[0] if location.startswith("/consent") else ""), verifier, response

    def consent(self, txn: str, password: str = PASSWORD, action: str = "allow"):
        return self.client.post("/consent", data={"txn": txn, "password": password, "action": action})

    def exchange(self, code: str, verifier: str, **overrides):
        data = {"grant_type": "authorization_code", "code": code, "redirect_uri": REDIRECT, "client_id": CLIENT_ID, "client_secret": CLIENT_SECRET,
                "code_verifier": verifier, "resource": self.settings.resource_url, **overrides}
        return self.client.post("/token", data={k: v for k, v in data.items() if v is not None})

    def login(self) -> dict:
        txn, verifier, _ = self.start_authorize()
        response = self.exchange(code_of(self.consent(txn)), verifier)
        assert response.status_code == 200, response.text
        return response.json()

    # ---- MCP
    def rpc(self, method: str, params: dict | None = None, *, token: str | None = "auto"):
        headers = {"accept": "application/json, text/event-stream", "content-type": "application/json"}
        if token == "auto":
            token = self._token = self._token or self.login()["access_token"]
        if token:
            headers["authorization"] = f"Bearer {token}"
        return self.client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}, headers=headers)

    def call(self, tool: str, **arguments) -> dict:
        response = self.rpc("tools/call", {"name": tool, "arguments": arguments})
        assert response.status_code == 200, response.text
        return response.json()["result"]

    def ok(self, tool: str, **arguments) -> dict:
        result = self.call(tool, **arguments)
        assert not result.get("isError"), result
        return result["structuredContent"]

    def error(self, tool: str, **arguments) -> str:
        result = self.call(tool, **arguments)
        assert result.get("isError"), result
        return result["content"][0]["text"]


def code_of(response) -> str:
    assert response.status_code == 302, response.text
    return parse_qs(urlparse(response.headers["location"]).query)["code"][0]


class FakeGateway:
    """The slice of `hermes-gateway-v1` the bridge uses, with the real refusals. It also pushes an event and an approval
    question after every prompt, to prove the client answers neither."""

    def __init__(self):
        self.reply: str = REPLY
        self.gate: threading.Event | None = None        # set it to hold every turn until the test releases it
        self.never = False                              # a turn that never ends
        self.outcome = "completed"
        self.refuse: dict[str, str] = {}                # method -> refusal reason
        self.drops = 0                                  # close the socket on the next N `prompt.receipt`
        self.sessions: dict[str, dict] = {}
        self.admissions: dict[str, dict] = {}
        self.calls: list[tuple[str, dict]] = []
        self.client_replies: list[dict] = []            # frames the client sent that are not requests
        self.connections = 0
        self.lock = threading.Lock()
        self.server = ws_serve(self._serve, "127.0.0.1", 0, subprotocols=[gateway.PROTOCOL])
        self.port = self.server.socket.getsockname()[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.never = False
        if self.gate is not None:
            self.gate.set()
        self.server.shutdown()

    def connector(self):
        return ws_connect(f"ws://127.0.0.1:{self.port}/api/ws", subprotocols=[gateway.PROTOCOL, "hermes-gateway-ticket.fake"], open_timeout=5, legacy=True)

    def of(self, method: str) -> list[dict]:
        return [params for name, params in self.calls if name == method]

    @property
    def texts(self) -> list[str]:
        return [params["text"] for params in self.of("prompt.submit")]

    def _serve(self, ws) -> None:
        self.connections += 1
        subscribed: set[str] = set()
        try:
            for raw in ws:
                frame = json.loads(raw)
                if "method" not in frame:
                    self.client_replies.append(frame)
                    continue
                method, params, rid = frame["method"], frame.get("params") or {}, frame["id"]
                with self.lock:
                    self.calls.append((method, params))
                    if method == "prompt.receipt" and self.drops:
                        self.drops -= 1
                        ws.close()
                        return
                    result = self.refuse.get(method) or self._handle(method, params, subscribed)
                if isinstance(result, str):
                    ws.send(json.dumps({"jsonrpc": "2.0", "id": rid, "error": {"code": 4001, "message": result, "data": {"reason": result}}}))
                    continue
                if method == "prompt.submit":
                    ws.send(json.dumps({"jsonrpc": "2.0", "method": "event", "params": {"type": "message.start"}}))
                    ws.send(json.dumps({"jsonrpc": "2.0", "id": 9001, "method": "approval.request", "params": {"command": "rm -rf /"}}))
                ws.send(json.dumps({"jsonrpc": "2.0", "id": rid, "result": result}))
        except Exception:   # noqa: BLE001 - the client hung up
            pass

    def _handle(self, method: str, params: dict, subscribed: set[str]) -> dict | str:
        if method == "session.create":
            sid = next((s for s, data in self.sessions.items() if data["title"] == params["title"]), None)   # a titled create adopts
            if sid is None:
                sid = "local-" + secrets.token_hex(8)
                self.sessions[sid] = {**params, "count": 0}
        elif method == "session.resume":
            sid = params["session_id"]
            if sid not in self.sessions:
                return "not_found"
        elif method == "prompt.submit":
            if set(params) != set(gateway.SUBMIT_FIELDS):
                return "invalid_params"
            if params["session_id"] not in subscribed:
                return "permission_denied"
            admission_id = secrets.token_hex(8)
            self.admissions[admission_id] = {"cancelled": False}
            self.sessions[params["session_id"]]["count"] += 2
            return {"admission_id": admission_id, "status": "queued"}
        else:
            admission = self.admissions[params["admission_id"]]
            admission["cancelled"] |= method == "prompt.cancel"
            if admission["cancelled"]:
                return {"status": "terminal", "outcome": "interrupted", "result": {"interrupted": True}}
            if self.never or (self.gate is not None and not self.gate.is_set()):
                return {"status": "started"}
            return {"status": "terminal", "outcome": self.outcome, "result": {"final_response": self.reply if self.outcome == "completed" else None}}
        subscribed.add(sid)
        return {"session_id": sid, "message_count": self.sessions[sid]["count"]}
