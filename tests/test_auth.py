"""OAuth: nothing is open, the consent page asks for the owner's password, PKCE and the client secret are enforced."""
from __future__ import annotations

import time
from urllib.parse import parse_qs, urlparse

import pytest
from fakes import CLIENT_ID, CLIENT_SECRET, PASSWORD, PUBLIC, REDIRECT, code_of

from hermes_mcp_bridge import auth, cli, config
from hermes_mcp_bridge.store import Store


def test_without_a_token_everything_is_401(s):
    for method in ("initialize", "tools/list", "tools/call"):
        response = s.rpc(method, token=None)
        assert response.status_code == 401
        assert f'resource_metadata="{PUBLIC}/.well-known/oauth-protected-resource/mcp"' in response.headers["www-authenticate"]
    assert s.rpc("tools/list", token="not-a-token").status_code == 401


def test_metadata_offers_pkce_and_no_dynamic_registration(s):
    meta = s.client.get("/.well-known/oauth-authorization-server").json()
    assert meta["issuer"] == PUBLIC and meta["code_challenge_methods_supported"] == ["S256"] and "registration_endpoint" not in meta
    assert s.client.post("/register", json={"redirect_uris": [REDIRECT]}).status_code in (404, 405)


def test_full_flow_wrong_then_right_password(s):
    txn, verifier, _ = s.start_authorize()
    page = s.client.get("/consent", params={"txn": txn})
    assert page.status_code == 200 and 'type="password"' in page.text
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"] and page.headers["cache-control"] == "no-store"

    wrong = s.consent(txn, "not-the-password")
    assert wrong.status_code == 401 and "location" not in wrong.headers
    right = s.consent(txn)
    back = urlparse(right.headers["location"])
    assert f"{back.scheme}://{back.netloc}{back.path}" == REDIRECT and parse_qs(back.query)["state"] == ["st-1"]

    body = s.exchange(code_of(right), verifier).json()
    assert body["token_type"] == "Bearer" and body["expires_in"] == 3600
    assert s.rpc("tools/list", token=body["access_token"]).status_code == 200
    assert s.exchange(code_of(right), verifier).json()["error"] == "invalid_grant"    # the code is single use
    assert s.consent(txn).status_code == 400                                          # and the consent cannot be replayed


def test_deny_sends_no_code(s):
    query = parse_qs(urlparse(s.consent(s.start_authorize()[0], "", action="deny").headers["location"]).query)
    assert query["error"] == ["access_denied"] and "code" not in query


def test_token_endpoint_rejects_bad_verifier_secret_and_client(s):
    txn, verifier, _ = s.start_authorize()
    code = code_of(s.consent(txn))
    assert s.exchange(code, "another-verifier-that-does-not-match-the-challenge").json()["error"] == "invalid_grant"
    for bad in ({"client_secret": "x" * 40}, {"client_secret": None}, {"client_id": "someone-else"}):
        assert s.exchange(code, verifier, **bad).status_code == 401
    assert s.exchange(code, verifier).status_code == 200


def test_client_secret_basic_also_works(s):
    txn, verifier, _ = s.start_authorize()
    data = {"grant_type": "authorization_code", "code": code_of(s.consent(txn)), "redirect_uri": REDIRECT, "code_verifier": verifier}
    assert s.client.post("/token", data=data, auth=(CLIENT_ID, "x" * 40)).status_code == 401
    assert s.client.post("/token", data=data, auth=(CLIENT_ID, CLIENT_SECRET)).status_code == 200


@pytest.mark.parametrize("overrides", [
    {"redirect_uri": "https://evil.example/callback"}, {"redirect_uri": "https://claude.ai.evil.example/api/mcp/auth_callback"},
    {"client_id": "unknown"}, {"code_challenge": None}, {"code_challenge_method": "plain"}, {"response_type": "token"}])
def test_authorize_rejects_bad_requests_before_the_consent_page(s, overrides):
    txn, _, response = s.start_authorize(**overrides)
    location = response.headers.get("location", "")
    assert not txn and "code=" not in location and "evil.example" not in location


def test_host_and_origin_are_checked_on_every_route(s):
    assert s.client.get("/consent", headers={"host": "evil.example"}).status_code == 421
    assert s.client.post("/consent", headers={"origin": "https://evil.example"}).status_code == 403


def test_lockout_and_unlock(s, monkeypatch):
    txn, _, _ = s.start_authorize()
    for _ in range(config.LOCKOUT_AFTER - 1):
        assert s.consent(txn, "bad").status_code == 401
    assert s.consent(txn, "bad").status_code == 429
    with monkeypatch.context() as patched:      # locked: even the right password is refused, without being evaluated
        patched.setattr(auth, "verify_password", lambda *a: pytest.fail("password evaluated while locked"))
        assert s.consent(txn, PASSWORD).status_code == 429
    assert cli.main(["unlock"]) == 0
    assert s.consent(txn).status_code == 302


def test_lockout_grows_and_survives_a_restart(tmp_path):
    now = [1000.0]
    lock = auth.Lockout(Store(tmp_path / "s"), clock=lambda: now[0])
    for _ in range(config.LOCKOUT_AFTER):
        lock.fail()
    assert lock.locked_for() == config.LOCKOUT_BASE_S
    now[0] += config.LOCKOUT_BASE_S + 1
    lock.fail()
    assert auth.Lockout(Store(tmp_path / "s"), clock=lambda: now[0]).locked_for() == 2 * config.LOCKOUT_BASE_S
    for _ in range(20):
        lock.fail()
    assert lock.locked_for() == config.LOCKOUT_MAX_S


def test_refresh_rotates_and_old_tokens_die(s):
    first = s.login()
    data = {"grant_type": "refresh_token", "refresh_token": first["refresh_token"], "client_id": CLIENT_ID, "client_secret": CLIENT_SECRET}
    new = s.client.post("/token", data=data).json()
    assert s.rpc("tools/list", token=new["access_token"]).status_code == 200
    assert s.rpc("tools/list", token=first["access_token"]).status_code == 401
    assert s.client.post("/token", data=data).json()["error"] == "invalid_grant"


def test_access_token_expires(s, monkeypatch):
    token, later = s.login()["access_token"], time.time() + config.ACCESS_TOKEN_TTL_S + 5
    monkeypatch.setattr("hermes_mcp_bridge.store.time.time", lambda: later)
    assert s.rpc("tools/list", token=token).status_code == 401


def test_revoke_all_and_tokens_are_hashed_on_disk(s):
    token = s.login()["access_token"]
    assert token.encode() not in b"".join(p.read_bytes() for p in s.settings.state_dir.glob("bridge.db*"))
    assert cli.main(["revoke-all"]) == 0
    assert s.rpc("tools/list", token=token).status_code == 401


def test_init_writes_private_files_and_prints_no_secret(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("BRIDGE_STATE_DIR", str(tmp_path / "state"))
    env, cred = tmp_path / "c" / "env", tmp_path / "c" / "credentials.txt"
    argv = ["init", "--public-url", "https://bridge.example.com", "--env-file", str(env), "--credentials-file", str(cred)]
    assert cli.main(argv) == 0 and cli.main(argv) == 1        # never overwrites without --rotate
    values = dict(line.split("=", 1) for line in env.read_text().splitlines())
    settings = config.load_settings(values)
    shown = capsys.readouterr().out
    assert settings.secrets.client_secret not in shown and values["BRIDGE_PASSWORD_HASH"] not in shown
    assert env.stat().st_mode & 0o777 == cred.stat().st_mode & 0o777 == 0o600
    password = cred.read_text().split("password: ")[1].strip()
    assert password not in env.read_text() and auth.verify_password(password, settings.secrets.password_hash)
    assert cli.main([*argv, "--rotate"]) == 0 and config.load_settings(dict(l.split("=", 1) for l in env.read_text().splitlines())) != settings


@pytest.mark.parametrize("change", [{"BRIDGE_PUBLIC_URL": ""}, {"BRIDGE_PUBLIC_URL": "http://bridge.example.com"}, {"BRIDGE_PUBLIC_URL": "https://x.example/path"},
                                    {"BRIDGE_TOKEN_KEY": "short"}, {"BRIDGE_CLIENT_ID": ""}, {"BRIDGE_EXTRA_REDIRECT_URIS": "https://evil.example/cb"}])
def test_bad_settings_do_not_start(change):
    env = {"BRIDGE_PUBLIC_URL": PUBLIC, "BRIDGE_CLIENT_ID": "c", "BRIDGE_CLIENT_SECRET": "s" * 40, "BRIDGE_PASSWORD_HASH": "scrypt:x", "BRIDGE_TOKEN_KEY": "k" * 40}
    assert config.load_settings(env).public_url == PUBLIC
    with pytest.raises(config.ConfigError):
        config.load_settings({**env, **change})
