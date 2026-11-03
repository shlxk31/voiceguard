"""
tests/test_live_api.py

HTTP-level tests of the full app (src/api/secure_voice_app.py) with real
model inference, a throw-away database, and the LLM assistant switched off
(so the run is offline and reproducible).

    .venv/bin/python -m pytest tests/test_live_api.py -q -s      (~2-3 min)

Uses the `adapt` browser captures (one speaker, real microphone) as the
enrolled user, and other users' captures as impostors.
"""

from __future__ import annotations

import io
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cryptography.fernet import Fernet  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import src.api.secure_voice_app as appmod  # noqa: E402
from src.assistant.challenge import ChallengeBook, digits_in  # noqa: E402
from src.assistant.groq_client import GroqAssistant  # noqa: E402
from src.context.profile import ProfileStore  # noqa: E402
from src.context.vault import TemplateVault  # noqa: E402

CAP = ROOT / "data" / "captures"
ADAPT_LIVE = sorted((CAP / "adapt" / "live").glob("*.webm"))
ADAPT_OTHER = sorted((CAP / "adapt" / "adapt").glob("*.webm"))
OTHER_ENROL = sorted((CAP / "atharva" / "enroll").glob("*.webm"))[:5]

pytestmark = pytest.mark.skipif(not ADAPT_LIVE, reason="data/captures not present")


@pytest.fixture(scope="module")
def client():
    tmp = Path(tempfile.mkdtemp(prefix="vg_api_"))
    appmod._models.clear()
    appmod._models["profiles"] = ProfileStore(tmp / "t.db", vault=TemplateVault(Fernet.generate_key()))
    offline = GroqAssistant()
    offline.api_key = ""                       # no network, deterministic
    appmod._models["assistant"] = offline
    appmod.AUDIO_DIR = tmp
    appmod.ARCHIVE = False
    c = TestClient(appmod.app)
    assert c.post("/api/login", data={"user_id": "alice", "seed_history": "false"}).status_code == 200
    yield c
    appmod._models.clear()


def _files(paths):
    return [("files", (p.name, p.read_bytes(), "audio/webm")) for p in paths]


def _wav(audio):
    b = io.BytesIO()
    sf.write(b, audio, 16000, format="WAV", subtype="PCM_16")
    return b.getvalue()


def test_01_enrolment_rejects_duplicates(client):
    r = client.post("/api/enroll", files=_files([ADAPT_LIVE[0]] * 3))
    assert r.status_code == 422
    j = r.json()
    assert j["enrolled"] is False and j["n_samples"] == 1
    assert all("duplicate" in c["reason"] for c in j["clips"][1:])


def test_02_enrolment_succeeds_and_encrypts(client):
    r = client.post("/api/enroll", files=_files(ADAPT_LIVE[:3]))
    j = r.json()
    print("\nenrol:", j["mode"], j["n_samples"], [c["reason"] for c in j["clips"] if not c["accepted"]])
    assert r.status_code == 200 and j["enrolled"] and j["mode"] == "new"
    store = appmod._profiles()
    with store._conn() as c:
        row = c.execute("SELECT embedding, template_enc FROM users WHERE user_id='alice'").fetchone()
    assert row["embedding"] is None and row["template_enc"].startswith("gAAAA")  # Fernet token


def test_03_genuine_live_user(client):
    verdicts = []
    for p in ADAPT_OTHER[:4]:
        j = client.post("/api/authorize", files={"file": (p.name, p.read_bytes(), "audio/webm")},
                        data={"speak": "false"}).json()
        ev = {e["layer_id"]: e["llr"] for e in j["evidence"]}
        print(f"genuine {p.name}: {j['verdict']:34s} L1={ev['L1']} L2={ev['L2']} L3={ev['L3']} "
              f"stake={j['stake']['stake']:.0f} rule={j['reasons'][0]['rule']}")
        verdicts.append(j["verdict"])
    # A genuine user is never treated as an attacker or impostor.
    assert not {"REJECTED", "SUSPICIOUS ACTIVITY"} & set(verdicts)


def test_04_exact_replay_is_suspicious(client):
    p = ADAPT_OTHER[0]                         # already presented in test_03
    j = client.post("/api/authorize", files={"file": ("x.webm", p.read_bytes(), "audio/webm")},
                    data={"speak": "false"}).json()
    print("replay:", j["verdict"], j["reasons"][0]["detail"])
    assert j["verdict"] == "SUSPICIOUS ACTIVITY" and j["reasons"][0]["rule"] == "R1 replay"


def test_05_enrolment_clip_replayed_is_suspicious(client):
    p = ADAPT_LIVE[1]
    j = client.post("/api/authorize", files={"file": ("x.webm", p.read_bytes(), "audio/webm")},
                    data={"speak": "false"}).json()
    assert j["verdict"] == "SUSPICIOUS ACTIVITY"


def test_06_short_clip_is_insufficient_not_attack(client):
    a = appmod._decode(ADAPT_OTHER[5].read_bytes())[:9600]          # 0.6 s
    j = client.post("/api/authorize", files={"file": ("s.wav", _wav(a), "audio/wav")},
                    data={"speak": "false"}).json()
    print("short:", j["verdict"], j["reasons"][0]["detail"])
    assert j["verdict"] == "INSUFFICIENT AUDIO QUALITY"


def test_07_impostor_never_authenticated(client):
    for p in OTHER_ENROL:
        j = client.post("/api/authorize", files={"file": (p.name, p.read_bytes(), "audio/webm")},
                        data={"speak": "false"}).json()
        print(f"impostor {p.name}: {j['verdict']} L1 LLR="
              f"{next(e['llr'] for e in j['evidence'] if e['layer_id'] == 'L1')}")
        # The stake without L4 is the policy default (Rs.5,000, "high").
        assert j["verdict"] != "AUTHENTICATED" or j["stake"]["stake"] < 5000


def test_08_forged_prior_llr_is_ignored(client):
    """The old endpoint trusted prior_llr from the client. It must not."""
    p = ADAPT_OTHER[6]
    j = client.post("/api/authorize", files={"file": (p.name, p.read_bytes(), "audio/webm")},
                    data={"speak": "false"}).json()
    print("pre-challenge:", j["verdict"], "challenge issued:", bool(j.get("challenge")))
    if not j.get("challenge"):
        pytest.skip(f"no challenge issued (verdict {j['verdict']})")
    # Answer with a clip that does NOT contain the digits, and a forged prior.
    q = ADAPT_OTHER[7]
    r = client.post("/api/challenge", files={"file": (q.name, q.read_bytes(), "audio/webm")},
                    data={"challenge_id": j["challenge"]["challenge_id"], "prior_llr": "100",
                          "amount": "1", "speak": "false"}).json()
    print("challenge with forged prior:", r["verdict"], r["prior_llr"], r["challenge_check"])
    assert r["verdict"] != "AUTHENTICATED"
    assert r["prior_llr"] == pytest.approx(j["fused_llr"])
    # Single use: the same challenge cannot be answered twice.
    r2 = client.post("/api/challenge", files={"file": (q.name, q.read_bytes(), "audio/webm")},
                     data={"challenge_id": j["challenge"]["challenge_id"]})
    assert r2.status_code == 409


def test_09_reset_and_takeover_blocked(client):
    # The last AUTHENTICATED attempt (if any) is older than nothing: force the
    # check by clearing attempts, so no recent verification exists.
    with appmod._profiles()._conn() as c:
        c.execute("DELETE FROM auth_attempts WHERE verdict='AUTHENTICATED'")
    assert client.post("/api/reset").status_code == 403
    r = client.post("/api/enroll", files=_files(OTHER_ENROL[:4]))
    print("takeover attempt:", r.status_code, r.json().get("mode"), r.json().get("error", "")[:80])
    assert r.json()["enrolled"] is False


def test_10_audit_trail(client):
    h = client.get("/api/history?n=50").json()
    kinds = {e["event_type"] for e in h["events"]}
    print("events:", sorted(kinds), "attempts:", len(h["attempts"]))
    assert "replay_detected" in kinds and "template_replacement_blocked" in kinds
    assert len(h["attempts"]) >= 8


def test_11_digit_challenge_asr():
    """Real ASR on spoken digits (macOS `say`, local faster-whisper)."""
    if sys.platform != "darwin":
        pytest.skip("uses the macOS `say` voice")
    tmp = Path(tempfile.mkdtemp())
    hits = 0
    for digits in ("74291", "30586", "18804"):
        words = " ".join(["zero", "one", "two", "three", "four", "five", "six", "seven",
                          "eight", "nine"][int(d)] for d in digits)
        out = tmp / f"{digits}.aiff"
        subprocess.run(["say", "-o", str(out), words], check=True)
        heard = appmod._nlu().understand(appmod._decode(out.read_bytes())).transcript
        ok = ChallengeBook.check(digits, heard).matched
        print(f"digits {digits}: heard {heard!r} -> {digits_in(heard)} matched={ok}")
        hits += ok
    assert hits == 3
    assert not ChallengeBook.check("74291", "hey alexa turn off the lights").matched
