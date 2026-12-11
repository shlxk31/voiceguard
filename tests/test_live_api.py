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
from src.auth.service import VoiceAuthService  # noqa: E402
from src.context.profile import ProfileStore  # noqa: E402
from src.context.vault import TemplateVault  # noqa: E402

CAP = ROOT / "data" / "captures"
ADAPT_LIVE = sorted((CAP / "adapt" / "live").glob("*.webm"))
ADAPT_OTHER = sorted((CAP / "adapt" / "adapt").glob("*.webm"))
OTHER_ENROL = sorted((CAP / "atharva" / "enroll").glob("*.webm"))[:5]
OTHER_AUTH = sorted((CAP / "damo" / "authorize").glob("*.webm")) + \
    sorted((CAP / "demo" / "authorize").glob("*.webm"))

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
    r = client.post("/api/enroll", files=_files(ADAPT_LIVE[:4]))
    j = r.json()
    print("\nenrol:", j["mode"], j["n_samples"], [c["reason"] for c in j["clips"] if not c["accepted"]])
    assert r.status_code == 200 and j["enrolled"] and j["mode"] == "new"
    store = appmod._profiles()
    with store._conn() as c:
        row = c.execute("SELECT embedding, template_enc FROM users WHERE user_id='alice'").fetchone()
    assert row["embedding"] is None and row["template_enc"].startswith("gAAAA")  # Fernet token


def test_02c_enrolment_with_failed_model_is_refused_cleanly(monkeypatch):
    def boom(_):
        raise RuntimeError("simulated AASIST failure")
    monkeypatch.setattr(appmod.signal, "l3_score", boom)
    store = ProfileStore(Path(tempfile.mkdtemp()) / "e.db", vault=TemplateVault(Fernet.generate_key()))
    store.create_user("bob", "bob")
    svc = VoiceAuthService(store, appmod._calibrators())
    res = svc.enroll(store.get_user("bob"), [p.read_bytes() for p in ADAPT_LIVE[5:9]])
    print("enrol with AASIST down:", res["enrolled"], res["clips"][0]["reason"][:80])
    assert res["enrolled"] is False
    assert all("required model failed" in c["reason"] for c in res["clips"])


def test_03_genuine_live_user(client):
    verdicts = []
    for p in ADAPT_OTHER[:4]:
        j = client.post("/api/authorize", files={"file": (p.name, p.read_bytes(), "audio/webm")},
                        data={"speak": "false"}).json()
        ev = {e["layer_id"]: e["llr"] for e in j["evidence"]}
        print(f"genuine {p.name}: {j['verdict']:34s} fused={ev.get('F')} L1={ev['L1']} "
              f"L3={ev['L3']} rule={j['reasons'][0]['rule']} {j['meta']['processing_ms']:.0f} ms")
        verdicts.append(j["verdict"])
    # A genuine user is never treated as an attacker or impostor.
    assert not {"REJECTED", "SUSPICIOUS ACTIVITY"} & set(verdicts)


def test_04_exact_replay_is_suspicious(client):
    p = ADAPT_OTHER[0]                         # already presented in test_03
    j = client.post("/api/authorize", files={"file": ("x.webm", p.read_bytes(), "audio/webm")},
                    data={"speak": "false"}).json()
    print("replay:", j["verdict"], j["reasons"][0]["detail"])
    assert j["verdict"] == "SUSPICIOUS ACTIVITY" and j["reasons"][0]["rule"] == "S1 replay"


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


@pytest.mark.xfail(
    strict=True,
    reason="Known live-policy false accepts: 8/42 held-out browser impostor clips were authenticated",
)
def test_07_impostor_never_authenticated(client):
    for p in OTHER_AUTH:
        j = client.post("/api/authorize", files={"file": (p.name, p.read_bytes(), "audio/webm")},
                        data={"speak": "false"}).json()
        print(f"impostor {p.parent.parent.name}/{p.name}: {j['verdict']} "
              f"fused={next((e['llr'] for e in j['evidence'] if e['layer_id'] == 'F'), None)}")
        assert j["verdict"] != "AUTHENTICATED"


def _pending(prior=0.0):
    return appmod._challenges().issue("alice", [prior], "test", rounds=1)


def test_08_forged_prior_and_wrong_digits(client):
    """The old endpoint trusted prior_llr from the client. It must not; and a
    clip that does not contain the digits fails the challenge."""
    c = _pending(0.0)
    q = ADAPT_OTHER[7]
    r = client.post("/api/challenge", files={"file": (q.name, q.read_bytes(), "audio/webm")},
                    data={"challenge_id": c.challenge_id, "prior_llr": "100", "amount": "1",
                          "speak": "false"}).json()
    print("forged prior:", r["verdict"], r["prior_llr"], r["challenge_check"])
    assert r["prior_llr"] == [0.0]
    assert r["verdict"] == "REJECTED" and r["reasons"][0]["rule"] == "S4 challenge prompt"


def test_08b_reused_challenge(client):
    c = _pending()
    q = ADAPT_OTHER[8]
    client.post("/api/challenge", files={"file": (q.name, q.read_bytes(), "audio/webm")},
                data={"challenge_id": c.challenge_id})
    r2 = client.post("/api/challenge", files={"file": (q.name, q.read_bytes(), "audio/webm")},
                     data={"challenge_id": c.challenge_id})
    assert r2.status_code == 409


def test_08c_expired_challenge(client):
    from src.assistant.challenge import TTL_S
    c = _pending()
    c.created -= TTL_S + 1
    q = ADAPT_OTHER[9]
    r = client.post("/api/challenge", files={"file": (q.name, q.read_bytes(), "audio/webm")},
                    data={"challenge_id": c.challenge_id})
    assert r.status_code == 409


def test_08d_malformed_audio(client):
    r = client.post("/api/authorize", files={"file": ("x.webm", b"not audio at all" * 50, "audio/webm")})
    assert r.status_code == 400 and "decode" in r.json()["error"]


def test_08e_model_failure_fails_closed(client, monkeypatch):
    def boom(_):
        raise RuntimeError("simulated AASIST failure")
    monkeypatch.setattr(appmod.signal, "l3_score", boom)
    p = ADAPT_OTHER[10]
    j = client.post("/api/authorize", files={"file": (p.name, p.read_bytes(), "audio/webm")},
                    data={"speak": "false"}).json()
    print("model failure:", j["verdict"], j["reasons"][0]["detail"][:100])
    assert j["verdict"] == "REJECTED" and j["reasons"][0]["rule"] == "S3 model failure"


def test_08g_comparison_only_model_failure_does_not_block(client, monkeypatch):
    def boom(_):
        raise RuntimeError("simulated original-AASIST failure")
    monkeypatch.setattr(appmod.signal, "l3_original_score", boom)
    p = ADAPT_OTHER[13]
    j = client.post("/api/authorize", files={"file": (p.name, p.read_bytes(), "audio/webm")},
                    data={"speak": "false"}).json()
    print("original AASIST down:", j["verdict"], j["reasons"][0]["rule"], j["features"]["lo_orig"])
    assert j["features"]["lo_orig"] is None
    assert j["reasons"][0]["rule"] != "S3 model failure"


def test_08f_synthetic_verdict_blocks(client, monkeypatch):
    monkeypatch.setattr(appmod.signal, "l3_score", lambda _: (0.9999, 1.0))
    p = ADAPT_OTHER[12]
    j = client.post("/api/authorize", files={"file": (p.name, p.read_bytes(), "audio/webm")},
                    data={"speak": "false"}).json()
    print("synthetic:", j["verdict"], j["reasons"][0]["detail"][:100])
    assert j["verdict"] == "SUSPICIOUS ACTIVITY" and j["reasons"][0]["rule"] == "S6 synthetic speech"
    assert j["challenge"] is None


def test_09_reset_and_takeover_blocked(client):
    with appmod._profiles()._conn() as c:
        c.execute("DELETE FROM auth_attempts WHERE verdict='AUTHENTICATED'")
    assert client.post("/api/reset").status_code == 403
    r = client.post("/api/enroll", files=_files(OTHER_ENROL[:4]))
    j = r.json()
    print("takeover attempt:", r.status_code, j.get("mode"), j.get("error", "")[:90])
    assert j["enrolled"] is False and j["mode"] == "blocked"


def test_09b_template_update_needs_recent_verification(client):
    # Without a recent AUTHENTICATED check, even the genuine voice cannot change the template.
    j = client.post("/api/enroll", files=_files(ADAPT_LIVE[9:13])).json()
    assert j["enrolled"] is False and j["mode"] == "blocked"
    for p in ADAPT_OTHER[14:20]:
        v = client.post("/api/authorize", files={"file": (p.name, p.read_bytes(), "audio/webm")},
                        data={"speak": "false"}).json()
        if v["verdict"] == "AUTHENTICATED":
            break
    assert v["verdict"] == "AUTHENTICATED"
    j = client.post("/api/enroll", files=_files(ADAPT_LIVE[9:13])).json()
    print("update after verification:", j["mode"], j.get("match_to_existing"))
    assert j["enrolled"] is True and j["mode"] == "update"


def test_10_audit_trail(client):
    h = client.get("/api/history?n=50").json()
    kinds = {e["event_type"] for e in h["events"]}
    print("events:", sorted(kinds), "attempts:", len(h["attempts"]))
    assert {"replay_detected", "reset_blocked", "model_failure", "challenge_failed"} <= kinds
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


def test_12_external_api_unavailable(client):
    """The LLM assistant is offline in this fixture: authentication must work,
    and the reply must come from the deterministic template."""
    assert not appmod._assistant().available
    p = ADAPT_OTHER[11]
    j = client.post("/api/authorize", files={"file": (p.name, p.read_bytes(), "audio/webm")},
                    data={"speak": "false"}).json()
    print("offline assistant:", j["verdict"], j["assistant"]["source"], j["context"])
    assert j["verdict"] and j["assistant"]["source"] == "template"


def test_13_security_summary_offline(client):
    j = client.get("/api/security_summary").json()
    print("summary:", j["source"], j["summary"][:160])
    assert j["source"] == "template" and "attempts" in j["summary"]
