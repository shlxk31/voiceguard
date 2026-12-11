"""
context/profile.py

Per-user accounts, enrolled voiceprints, and transaction history.

WHY THIS EXISTS
Layer 4 asks "is this request normal FOR THIS USER?" -- a question that is
meaningless without a user and without a history to be normal relative to.
Until now the demo had one global enrollment, so L4 could not exist even in
principle. This module supplies the missing state.

HONESTY NOTE THAT MUST APPEAR IN THE PAPER
We have no real deployment, therefore no real usage logs. Transaction
histories here are either (a) accumulated live during a demo session, or
(b) seeded from a declared synthetic generator. Any L4 result computed on
seeded history is a result on SIMULATED behaviour and must be reported as
such. L1 and L3 are evaluated on real corpora; L4 is not, and pretending
otherwise would be the kind of quiet overclaim that invalidates a paper.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .vault import TemplateVault

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "securevoice.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id     TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    embedding   TEXT,              -- JSON list, the enrolled ECAPA voiceprint
    n_enroll    INTEGER DEFAULT 0,
    passphrase  TEXT                 -- normalised text of the enrolled phrase
);
CREATE TABLE IF NOT EXISTS transactions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    TEXT NOT NULL,
    ts         TEXT NOT NULL,
    amount     REAL,
    recipient  TEXT,
    action     TEXT,
    transcript TEXT,
    outcome    TEXT,
    fused_llr  REAL,
    simulated  INTEGER DEFAULT 0,  -- 1 = seeded, not a real observation
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);
-- One row per clip submitted for enrolment, accepted or not. Rejected clips
-- are kept (without audio) so a failed enrolment can be explained later.
CREATE TABLE IF NOT EXISTS enrollment_samples (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id          TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    template_version INTEGER NOT NULL,
    accepted         INTEGER NOT NULL,
    reason           TEXT,
    embedding_enc    TEXT,          -- encrypted, accepted clips only
    audio_sha256     TEXT,          -- replay fingerprint of the exact PCM
    duration_s       REAL,
    speech_s         REAL,
    snr_db           REAL,
    quality          TEXT,
    consistency      REAL,          -- cosine to the other accepted clips
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);
-- Every authentication attempt, with every layer's output: the audit trail.
CREATE TABLE IF NOT EXISTS auth_attempts (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id     TEXT NOT NULL,
    user_id        TEXT,
    ts             TEXT NOT NULL,
    kind           TEXT NOT NULL,   -- authorize | challenge | verify
    verdict        TEXT NOT NULL,   -- AUTHENTICATED | REJECTED | ...
    outcome        TEXT NOT NULL,   -- ALLOW | CHALLENGE | DENY
    fused_llr      REAL,
    stake          REAL,
    layers_json    TEXT,            -- raw score + LLR per layer
    reasons_json   TEXT,            -- the rules that fired, in order
    integrity_json TEXT,
    audio_sha256   TEXT,
    fingerprint_enc TEXT,           -- encrypted embedding, for replay matching
    processing_ms  REAL
);
CREATE INDEX IF NOT EXISTS idx_attempts_user ON auth_attempts(user_id, ts);
CREATE INDEX IF NOT EXISTS idx_attempts_sha ON auth_attempts(audio_sha256);
CREATE TABLE IF NOT EXISTS security_events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         TEXT NOT NULL,
    user_id    TEXT,
    request_id TEXT,
    event_type TEXT NOT NULL,       -- replay_detected, synthetic_suspected, ...
    severity   TEXT NOT NULL,       -- info | warning | critical
    detail     TEXT
);
"""


@dataclass
class UserProfile:
    user_id: str
    display_name: str
    embedding: np.ndarray | None = None
    n_enroll: int = 0
    passphrase: str = ""
    history: list[dict] = field(default_factory=list)
    template_version: int = 0
    enrolled_at: str = ""

    @property
    def enrolled(self) -> bool:
        return self.embedding is not None

    @property
    def n_real(self) -> int:
        return sum(1 for h in self.history if not h.get("simulated"))

    @property
    def n_simulated(self) -> int:
        return sum(1 for h in self.history if h.get("simulated"))


class ProfileStore:
    """SQLite-backed user store. Small, synchronous, and good enough."""

    def __init__(self, path: Path | str = DB_PATH, vault: TemplateVault | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.vault = vault or TemplateVault()
        with self._conn() as c:
            c.executescript(_SCHEMA)
            # Additive migrations for databases created by earlier versions.
            cols = {r["name"] for r in c.execute("PRAGMA table_info(users)")}
            for col, decl in (("passphrase", "TEXT"), ("template_enc", "TEXT"),
                              ("template_version", "INTEGER DEFAULT 0"),
                              ("enrolled_at", "TEXT"), ("updated_at", "TEXT")):
                if col not in cols:
                    c.execute(f"ALTER TABLE users ADD COLUMN {col} {decl}")
            # Voiceprints used to be stored as plaintext JSON. Encrypt any that
            # remain and clear the plaintext column.
            for r in c.execute("SELECT user_id, embedding FROM users "
                               "WHERE embedding IS NOT NULL AND template_enc IS NULL").fetchall():
                vec = np.array(json.loads(r["embedding"]), dtype=np.float32)
                if vec.size:
                    c.execute("UPDATE users SET template_enc = ?, embedding = NULL, "
                              "template_version = MAX(COALESCE(template_version,0),1) "
                              "WHERE user_id = ?", (self.vault.seal(vec), r["user_id"]))
            c.execute("UPDATE users SET embedding = NULL WHERE template_enc IS NOT NULL")

    def _conn(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    # ------------------------------------------------------------ users --
    def create_user(self, user_id: str, display_name: str) -> UserProfile:
        with self._conn() as c:
            c.execute(
                "INSERT OR IGNORE INTO users (user_id, display_name, created_at) "
                "VALUES (?, ?, ?)",
                (user_id, display_name, datetime.utcnow().isoformat()),
            )
        return self.get_user(user_id)

    def list_users(self) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT user_id, display_name, n_enroll FROM users ORDER BY created_at"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_user(self, user_id: str) -> UserProfile | None:
        with self._conn() as c:
            row = c.execute("SELECT * FROM users WHERE user_id = ?",
                            (user_id,)).fetchone()
            if row is None:
                return None
            hist = c.execute(
                "SELECT ts, amount, recipient, action, transcript, outcome, simulated "
                "FROM transactions WHERE user_id = ? ORDER BY ts", (user_id,)
            ).fetchall()
        emb = self.vault.open(row["template_enc"])
        if emb is not None and not emb.size:
            emb = None
        return UserProfile(
            user_id=row["user_id"], display_name=row["display_name"],
            embedding=emb, n_enroll=row["n_enroll"] if emb is not None else 0,
            passphrase=row["passphrase"] or "",
            history=[dict(h) for h in hist],
            template_version=row["template_version"] or 0,
            enrolled_at=row["enrolled_at"] or "",
        )

    def set_embedding(self, user_id: str, embedding: np.ndarray, n_enroll: int) -> None:
        """Store a voiceprint (encrypted). An empty vector clears it."""
        vec = np.asarray(embedding, dtype=np.float32)
        with self._conn() as c:
            c.execute("UPDATE users SET template_enc = ?, embedding = NULL, n_enroll = ?, "
                      "updated_at = ? WHERE user_id = ?",
                      (self.vault.seal(vec) if vec.size else None, n_enroll,
                       datetime.utcnow().isoformat(), user_id))

    # -------------------------------------------------------- enrolment --
    def save_enrollment(self, user_id: str, centroid: np.ndarray,
                        samples: list[dict], *, replace: bool) -> int:
        """
        Persist one enrolment, atomically: either the new template AND every
        sample row are written, or nothing is.

        `replace=False` appends to the current template version (template
        update by a verified user); `replace=True` starts a new version, and
        samples from older versions stop contributing to verification.
        Rejected samples are logged with their reason and no embedding.
        Returns the template version written.
        """
        now = datetime.utcnow().isoformat()
        conn = self._conn()
        try:
            with conn:
                row = conn.execute("SELECT template_version FROM users WHERE user_id = ?",
                                   (user_id,)).fetchone()
                cur = (row["template_version"] or 0) if row else 0
                ver = cur + 1 if (replace or cur == 0) else cur
                n_acc = 0
                for s in samples:
                    acc = bool(s.get("accepted"))
                    n_acc += acc
                    conn.execute(
                        "INSERT INTO enrollment_samples (user_id, created_at, template_version, "
                        "accepted, reason, embedding_enc, audio_sha256, duration_s, speech_s, "
                        "snr_db, quality, consistency) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (user_id, now, ver, int(acc), s.get("reason", ""),
                         self.vault.seal(s["embedding"]) if acc else None,
                         s.get("audio_sha256"), s.get("duration_s"), s.get("speech_s"),
                         s.get("snr_db"), s.get("quality"), s.get("consistency")))
                n_total = conn.execute(
                    "SELECT COUNT(*) FROM enrollment_samples WHERE user_id = ? "
                    "AND template_version = ? AND accepted = 1", (user_id, ver)).fetchone()[0]
                conn.execute(
                    "UPDATE users SET template_enc = ?, embedding = NULL, n_enroll = ?, "
                    "template_version = ?, enrolled_at = COALESCE(CASE WHEN ? THEN NULL "
                    "ELSE enrolled_at END, ?), updated_at = ? WHERE user_id = ?",
                    (self.vault.seal(centroid), n_total, ver, int(ver != cur), now, now, user_id))
            return ver
        finally:
            conn.close()

    def enrollment_embeddings(self, user_id: str) -> list[np.ndarray]:
        """Accepted per-clip embeddings of the CURRENT template version."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT s.embedding_enc FROM enrollment_samples s JOIN users u "
                "ON u.user_id = s.user_id WHERE s.user_id = ? AND s.accepted = 1 "
                "AND s.template_version = u.template_version ORDER BY s.id",
                (user_id,)).fetchall()
        out = [self.vault.open(r["embedding_enc"]) for r in rows]
        return [v for v in out if v is not None]

    def clear_template(self, user_id: str) -> None:
        """Remove the voiceprint. Sample rows stay for the audit trail, but
        their embeddings are destroyed: a cleared voice must not linger."""
        with self._conn() as c:
            c.execute("UPDATE users SET template_enc = NULL, embedding = NULL, n_enroll = 0, "
                      "updated_at = ? WHERE user_id = ?",
                      (datetime.utcnow().isoformat(), user_id))
            c.execute("UPDATE enrollment_samples SET embedding_enc = NULL WHERE user_id = ?",
                      (user_id,))

    # --------------------------------------------------- audit and replay --
    def log_attempt(self, *, request_id: str, user_id: str | None, kind: str,
                    verdict: str, outcome: str, fused_llr: float | None,
                    stake: float | None, layers: dict, reasons: list,
                    integrity: dict, audio_sha256: str,
                    fingerprint: np.ndarray | None, processing_ms: float) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO auth_attempts (request_id, user_id, ts, kind, verdict, outcome, "
                "fused_llr, stake, layers_json, reasons_json, integrity_json, audio_sha256, "
                "fingerprint_enc, processing_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (request_id, user_id, datetime.utcnow().isoformat(), kind, verdict, outcome,
                 fused_llr, stake, json.dumps(layers), json.dumps(reasons),
                 json.dumps(integrity), audio_sha256,
                 self.vault.seal(fingerprint) if fingerprint is not None else None,
                 processing_ms))

    def log_event(self, event_type: str, severity: str, *, user_id: str | None = None,
                  request_id: str | None = None, detail: dict | None = None) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO security_events (ts, user_id, request_id, event_type, "
                      "severity, detail) VALUES (?,?,?,?,?,?)",
                      (datetime.utcnow().isoformat(), user_id, request_id, event_type,
                       severity, json.dumps(detail or {})))

    def recent_attempts(self, user_id: str, n: int = 20) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT request_id, ts, kind, verdict, outcome, fused_llr, stake, "
                "reasons_json, processing_ms FROM auth_attempts WHERE user_id = ? "
                "ORDER BY id DESC LIMIT ?", (user_id, n)).fetchall()
        return [dict(r) | {"reasons": json.loads(r["reasons_json"] or "[]")} for r in rows]

    def recent_events(self, user_id: str | None = None, n: int = 20) -> list[dict]:
        q = "SELECT ts, user_id, request_id, event_type, severity, detail FROM security_events"
        args: tuple = ()
        if user_id:
            q += " WHERE user_id = ?"
            args = (user_id,)
        with self._conn() as c:
            rows = c.execute(q + " ORDER BY id DESC LIMIT ?", args + (n,)).fetchall()
        return [dict(r) | {"detail": json.loads(r["detail"] or "{}")} for r in rows]

    def last_authenticated(self, user_id: str) -> str | None:
        """Timestamp of this user's most recent AUTHENTICATED attempt."""
        with self._conn() as c:
            r = c.execute("SELECT MAX(ts) FROM auth_attempts WHERE user_id = ? "
                          "AND verdict = 'AUTHENTICATED'", (user_id,)).fetchone()
        return r[0] if r else None

    def find_replay(self, audio_sha256: str, fingerprint: np.ndarray,
                    threshold: float) -> dict | None:
        """
        Has this exact recording been presented before -- by anyone?

        Two tests, either sufficient:
          * identical decoded PCM (the same file re-submitted), and
          * an embedding at cosine >= threshold to a stored fingerprint, which
            also catches the same recording re-encoded or trimmed.
        The threshold is set from data: re-submitted clips score 1.000, while
        the closest two DISTINCT recordings in data/captures reach 0.93.

        Linear scan with decryption: fine for a demo database, and the place
        an approximate-nearest-neighbour index would go at scale.
        """
        with self._conn() as c:
            hit = c.execute(
                "SELECT 'attempt' AS src, user_id, ts, request_id FROM auth_attempts "
                "WHERE audio_sha256 = ? UNION ALL SELECT 'enrolment', user_id, created_at, '' "
                "FROM enrollment_samples WHERE audio_sha256 = ? LIMIT 1",
                (audio_sha256, audio_sha256)).fetchone()
            if hit:
                return dict(hit) | {"match": "identical audio", "similarity": 1.0}
            rows = c.execute(
                "SELECT 'attempt' AS src, user_id, ts, request_id, fingerprint_enc AS f "
                "FROM auth_attempts WHERE fingerprint_enc IS NOT NULL UNION ALL "
                "SELECT 'enrolment', user_id, created_at, '', embedding_enc "
                "FROM enrollment_samples WHERE embedding_enc IS NOT NULL").fetchall()
        q = np.asarray(fingerprint, dtype=np.float32)
        best, best_row = -1.0, None
        for r in rows:
            v = self.vault.open(r["f"])
            if v is None or v.shape != q.shape:
                continue
            s = float(v @ q)
            if s > best:
                best, best_row = s, r
        if best_row is not None and best >= threshold:
            return {"src": best_row["src"], "user_id": best_row["user_id"],
                    "ts": best_row["ts"], "request_id": best_row["request_id"],
                    "match": "near-identical audio", "similarity": best}
        return None

    def set_passphrase(self, user_id: str, normalised_text: str) -> None:
        """
        Store the enrolled challenge phrase.

        Stored as normalised plaintext rather than a hash, because
        verification is fuzzy: ASR will not return the identical string twice,
        so an exact-match hash would reject the legitimate user constantly.
        The consequence is that a database compromise reveals the phrase --
        acceptable here only because the phrase is a SECOND factor layered on
        voice, never a credential on its own. A deployment holding real
        passphrases should use a random per-challenge prompt instead, which
        needs no stored secret at all.
        """
        with self._conn() as c:
            c.execute("UPDATE users SET passphrase = ? WHERE user_id = ?",
                      (normalised_text, user_id))

    def delete_user(self, user_id: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM transactions WHERE user_id = ?", (user_id,))
            c.execute("DELETE FROM users WHERE user_id = ?", (user_id,))

    # ----------------------------------------------------- transactions --
    def record(self, user_id: str, *, amount: float | None, recipient: str,
               action: str, transcript: str, outcome: str, fused_llr: float,
               simulated: bool = False, ts: str | None = None) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT INTO transactions (user_id, ts, amount, recipient, action, "
                "transcript, outcome, fused_llr, simulated) VALUES (?,?,?,?,?,?,?,?,?)",
                (user_id, ts or datetime.utcnow().isoformat(), amount, recipient,
                 action, transcript, outcome, fused_llr, int(simulated)),
            )

    def seed_history(self, user_id: str, n: int = 40, seed: int = 42) -> int:
        """
        Populate a DECLARED-SYNTHETIC spending history so L4 has something to
        be normal relative to during a demo. Log-normal amounts around a few
        hundred rupees with a small set of familiar recipients -- the shape of
        ordinary consumer spending, not fitted to any real data.
        """
        rng = np.random.default_rng(seed)
        recipients = ["savings", "amazon", "swiggy", "electricity board",
                      "mom", "landlord"]
        rows = []
        for i in range(n):
            amt = float(np.round(rng.lognormal(mean=6.0, sigma=0.9), 0))
            hour = int(np.clip(rng.normal(14, 4), 6, 23))
            ts = datetime(2026, 8, 1 + (i % 28), hour,
                          int(rng.integers(0, 60))).isoformat()
            rows.append((amt, recipients[int(rng.integers(0, len(recipients)))], ts))
        for amt, rcp, ts in rows:
            self.record(user_id, amount=amt, recipient=rcp, action="payment",
                        transcript="", outcome="ALLOW", fused_llr=0.0,
                        simulated=True, ts=ts)
        return len(rows)
