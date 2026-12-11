"""
context/vault.py

Encryption at rest for biometric material (voiceprints and replay
fingerprints).

WHY AN EMBEDDING NEEDS PROTECTING
An ECAPA embedding is not a password hash. It is a stable description of a
person's voice: it cannot be revoked, it can be used to identify the person
in other recordings, and template-inversion attacks can partially
reconstruct audio from it. Storing it as plaintext JSON (what this project
did before) means a copied database file leaks every enrolled voice.

WHAT THIS DOES
Fernet (AES-128-CBC + HMAC-SHA256, from the `cryptography` package) with a
key held OUTSIDE the database:

    1. $VOICEGUARD_TEMPLATE_KEY, if set (deployment), else
    2. data/.template_key, created on first use with mode 0600 (local demo).

data/ is gitignored, so the key never enters the repository. Losing the key
makes the stored templates unreadable -- users must re-enrol -- which is the
correct failure mode for biometric data.

WHAT THIS DOES NOT DO
It does not protect templates from code running inside the server process,
which must decrypt them to verify. That is the threat model of any
server-side verifier; on-device matching is the only way past it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from cryptography.fernet import Fernet, InvalidToken

KEY_PATH = Path(__file__).resolve().parents[2] / "data" / ".template_key"


def _load_key(path: Path = KEY_PATH) -> bytes:
    env = os.environ.get("VOICEGUARD_TEMPLATE_KEY")
    if env:
        return env.encode()
    if path.exists():
        return path.read_bytes().strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    key = Fernet.generate_key()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(key)
    return key


class TemplateVault:
    """Encrypts and decrypts float vectors and small JSON payloads."""

    def __init__(self, key: bytes | None = None):
        self._f = Fernet(key or _load_key())

    def seal(self, vec: np.ndarray) -> str:
        raw = np.asarray(vec, dtype=np.float32).tobytes()
        return self._f.encrypt(raw).decode()

    def open(self, token: str | None) -> np.ndarray | None:
        if not token:
            return None
        try:
            return np.frombuffer(self._f.decrypt(token.encode()), dtype=np.float32).copy()
        except InvalidToken:
            # Wrong or rotated key: treat as "no template", never as a match.
            return None

    def seal_json(self, obj) -> str:
        return self._f.encrypt(json.dumps(obj).encode()).decode()

    def open_json(self, token: str | None):
        if not token:
            return None
        try:
            return json.loads(self._f.decrypt(token.encode()))
        except InvalidToken:
            return None
