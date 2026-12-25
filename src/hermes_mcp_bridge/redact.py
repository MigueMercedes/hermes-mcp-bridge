"""Reply guard: what Hermes answers is scanned for secrets before it is stored or returned to the remote client.

Two layers. The patterns below always run. An optional command of yours (`BRIDGE_REDACT_CMD`, text on stdin, redacted
text on stdout) can also hide values only you know; when it is configured and fails, the guard fails closed and the reply
is not delivered. This is a net under the agent's own rule of never sending secrets, not a replacement for it: it catches
what looks like a credential, not a private fact written in plain words.
"""
from __future__ import annotations

import re
import subprocess
import unicodedata
from typing import Any, Callable

from .gateway import child_env

MARK = "[redacted]"
COMMAND_TIMEOUT_S = 60
_INVISIBLE = ("Cc", "Cf", "Cs", "Co", "Cn")

PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?(-----END [A-Z0-9 ]*PRIVATE KEY-----|\Z)", re.S),
    re.compile(r"\bsk-(ant-|proj-|or-)?[A-Za-z0-9_-]{20,}"),                                  # Anthropic, OpenAI, OpenRouter
    re.compile(r"\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}|\bgithub_pat_[A-Za-z0-9_]{30,}"),   # GitHub
    re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"),                                                  # Google API key
    re.compile(r"\bya29\.[0-9A-Za-z_-]{20,}"),                                                # Google OAuth access token
    re.compile(r"\bEAA[A-Za-z0-9]{30,}"),                                                     # Meta access token
    re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b"),                                               # AWS access key id
    re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),                                           # Slack
    re.compile(r"\b\d{8,10}:AA[A-Za-z0-9_-]{30,}"),                                           # Telegram bot token
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),        # JWT
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]{20,}=*"),
    re.compile(r"(?i)\b[a-z][a-z0-9+.-]*://[^\s/:@]+:[^\s/@]{3,}@"),                          # user:password@ in a URL
    # NAME=value / "name": "value" where the name says it is a credential
    re.compile(r"(?im)\b[A-Z0-9_]*(API_?KEY|SECRET|TOKEN|PASSWORD|PASSWD|PRIVATE_KEY|ACCESS_KEY)[A-Z0-9_]*"
               r"[\"']?\s*[=:]\s*[\"']?[^\s\"']{8,}"),
    re.compile(r"(?i)\b(contraseña|password)[\"']?\s*(es\b|is\b)\s*[\"'«]?[^\s\"'»]{6,}"),
)


class GuardUnavailable(Exception):
    """The configured command did not review the text: the reply must not be delivered."""


def visible(text: str) -> str:
    """NFC, unix newlines, and no control, format or private-use character: a token cannot hide by being split."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    return "".join(ch for ch in text if ch == "\n" or unicodedata.category(ch) not in _INVISIBLE)


def redact_patterns(text: str) -> tuple[str, int]:
    count = 0
    for pattern in PATTERNS:
        text, n = pattern.subn(MARK, text)
        count += n
    return text, count


def redact(text: str, *, command: tuple[str, ...] = (), runner: Callable[..., Any] = subprocess.run) -> tuple[str, int]:
    """(visible, redacted text; how many redactions the patterns made). Never logs the text."""
    text = visible(text)
    if command and text.strip():
        try:
            proc = runner(list(command), input=text, capture_output=True, text=True, timeout=COMMAND_TIMEOUT_S, env=child_env(), shell=False)
        except (OSError, subprocess.SubprocessError) as exc:
            raise GuardUnavailable(type(exc).__name__) from None
        if proc.returncode != 0 or not (proc.stdout or "").strip():
            raise GuardUnavailable(f"exit {proc.returncode}")
        text = visible(proc.stdout)
    return redact_patterns(text)
