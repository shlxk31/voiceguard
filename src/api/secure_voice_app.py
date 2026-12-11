"""
api/secure_voice_app.py

SecureVoice — explainable multi-layer voice authorization demo.

    .venv/bin/uvicorn src.api.secure_voice_app:app --port 8901
    open http://127.0.0.1:8901

WHAT MAKES THIS DIFFERENT FROM demo_app.py
The earlier demo showed two numbers and a verdict. This one shows the
*reasoning*: every layer's evidence in calibrated log-likelihood-ratio form,
how those combine, the cost-derived threshold for the requested amount, and
the margin by which the decision was made. Nothing on screen is a magic
number -- each traces to a model output or a formula (see risk/policy.py).

PIPELINE (one request)
    decode -> L0 integrity -> replay fingerprint -> L1 voiceprint, L2 liveness,
    L3 anti-spoofing (original + adapted) -> ASR -> L4 context
    -> deterministic safeguards -> trained fusion (models/fusion_model.json)
    -> one of five verdicts -> audit log -> spoken reply

There is no transaction-amount input to the decision: thresholds come from
validation error rates (risk/fusion.py), not from a rupee stake.

Everything that touches audio goes through src/auth/signal.py, the same
code the calibrators in models/calibrators_live.json were fitted on.
"""

import logging
import os
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse

from ..auth import signal
from ..auth.service import VoiceAuthService, REVERIFY_WINDOW_MIN
from ..risk.calibration import load_calibrators
from ..risk.engine import LAYER_INFO
from ..risk.fusion import FusionModel
from ..risk.assessment import RiskAssessor, INSUFFICIENT
from ..nlu.understand import CommandUnderstanding
from ..assistant.groq_client import GroqAssistant
from ..assistant.respond import ResponseComposer
from ..assistant.passphrase import verify as verify_passphrase, normalise as norm_phrase
from ..assistant.challenge import ChallengeBook
from ..context.l4 import ContextLayer
from ..context.profile import ProfileStore

SAMPLE_RATE = 16000
ROOT = Path(__file__).resolve().parent.parent.parent

#: Larger than any clip the UI can record (20 s of webm/opus is ~400 kB) by a
#: wide margin; a guard against memory exhaustion, not a quality rule.
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
MAX_ENROLL_CLIPS = 10

app = FastAPI(title="SecureVoice — explainable voice authorization")
log = logging.getLogger("securevoice")


@app.exception_handler(Exception)
async def _unhandled(request, exc: Exception):
    # Always JSON so the page can show the failure; nothing is approved on this path.
    log.exception("unhandled error on %s", request.url.path)
    code = 503 if isinstance(exc, FileNotFoundError) else 500
    return JSONResponse({"error": f"Server error, nothing was approved: {exc}"}, status_code=code)

#: Whose session this browser is in. Enrollment and history are per-user
#: because L4 asks "is this normal FOR THIS USER", which is meaningless
#: against a single global voiceprint.
_state = {"user_id": None}
_models = {}

#: Synthesised replies are written here and served back by /api/audio.
AUDIO_DIR = ROOT / "data" / "tts_cache"

#: Raw clips captured through the browser can be archived here, verbatim, in
#: the exact container the browser produced. This is how the domain-adaptation
#: and liveness corpora in data/captures were collected.
#:
#: Archiving is now OFF by default for enrolment and authorization traffic.
#: A recording of someone's voice is biometric data; keeping every attempt
#: indefinitely, unencrypted, by default, is the wrong default. The replay
#: defence does not need the audio -- it keeps an encrypted fingerprint in the
#: database. Set VOICEGUARD_ARCHIVE=1 to collect training data again. The
#: explicit data-collection endpoint (/api/capture) always archives, since
#: that is its only purpose.
#:
#: The audio never leaves the machine: ASR is local faster-whisper, and only
#: the transcript is sent to Groq.
CAPTURE_DIR = ROOT / "data" / "captures"
ARCHIVE = os.environ.get("VOICEGUARD_ARCHIVE", "0") == "1"


def _archive(user_id: str, kind: str, filename: str, data: bytes, force: bool = False) -> str:
    """Store one captured clip. Never raises -- archiving must not block auth."""
    if not (ARCHIVE or force):
        return ""
    try:
        ts = datetime.utcnow().strftime("%Y%m%dT%H%M%S%f")[:-3]
        ext = Path(filename or "").suffix or ".webm"
        d = CAPTURE_DIR / (user_id or "_anon") / kind
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{ts}{ext}"
        p.write_bytes(data)
        return str(p.relative_to(ROOT))
    except Exception:
        return ""


# ------------------------------------------------------------------ audio --
def _decode(data: bytes) -> np.ndarray:
    return signal.decode(data).audio


async def _read(f: UploadFile) -> bytes:
    data = await f.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"upload too large ({len(data) // 1024} kB)")
    return data


def _err(msg: str, code: int = 400) -> JSONResponse:
    return JSONResponse({"error": msg}, status_code=code)


# ----------------------------------------------------------------- models --
def _calibrators():
    """Live-pipeline calibrators when fitted (tools/fit_live_calibrators.py),
    else the original benchmark ones."""
    if "cals" not in _models:
        live = ROOT / "models" / "calibrators_live.json"
        path = live if live.exists() else ROOT / "models" / "calibrators.json"
        _models["cals"] = load_calibrators(path)
        _models["cals_source"] = path.name
    return _models["cals"]


def _fusion() -> FusionModel:
    if "fusion" not in _models:
        _models["fusion"] = FusionModel()
    return _models["fusion"]


def _assessor() -> RiskAssessor:
    if "assessor" not in _models:
        _models["assessor"] = RiskAssessor(_fusion(), _calibrators())
    return _models["assessor"]


def _nlu():
    if "nlu" not in _models:
        _models["nlu"] = CommandUnderstanding(model_size="base", device="cpu")
    return _models["nlu"]


def _profiles() -> ProfileStore:
    if "profiles" not in _models:
        _models["profiles"] = ProfileStore()
    return _models["profiles"]


def _service() -> VoiceAuthService:
    if "service" not in _models:
        _models["service"] = VoiceAuthService(_profiles(), _calibrators())
    return _models["service"]


def _challenges() -> ChallengeBook:
    if "challenges" not in _models:
        _models["challenges"] = ChallengeBook()
    return _models["challenges"]


def _assistant() -> GroqAssistant:
    if "assistant" not in _models:
        _models["assistant"] = GroqAssistant()
    return _models["assistant"]


def _l4() -> ContextLayer:
    if "l4" not in _models:
        _models["l4"] = ContextLayer(_assistant())
    return _models["l4"]


def _composer() -> ResponseComposer:
    if "composer" not in _models:
        _models["composer"] = ResponseComposer(_assistant(), AUDIO_DIR)
    return _models["composer"]


def _current():
    """The logged-in user's profile, or None."""
    uid = _state.get("user_id")
    return _profiles().get_user(uid) if uid else None


def _embed(audio: np.ndarray) -> np.ndarray:
    return signal.embed(audio)


# --------------------------------------------------------------- endpoints --
@app.get("/api/config")
async def config():
    u = _current()
    try:
        f = _fusion()
        fusion = {"features": f.features, "thresholds": f.thresholds.to_dict(),
                  "selected_because": f.meta.get("selected_because", "")}
    except FileNotFoundError as exc:
        fusion = {"error": str(exc)}
    return {
        "layers": [{"id": k, **v} for k, v in LAYER_INFO.items()],
        "calibrated_layers": sorted(_calibrators().keys()),
        "calibration_source": _models.get("cals_source"),
        "fusion": fusion,
        "assistant_available": _assistant().available,
        "has_passphrase": bool(u and u.passphrase),
        "users": _profiles().list_users(),
        "user": None if u is None else {
            "user_id": u.user_id, "display_name": u.display_name,
            "enrolled": u.enrolled, "n_enroll": u.n_enroll,
            "n_real": u.n_real, "n_simulated": u.n_simulated,
        },
    }


# --------------------------------------------------------------- accounts --
@app.post("/api/login")
async def login(user_id: str = Form(...), display_name: str = Form(""),
                seed_history: bool = Form(True)):
    """
    Select or create a user. Seeding gives L4's behavioural sub-signal a
    baseline to compare against; it is DECLARED SYNTHETIC and the UI says so.

    Selecting a user is NOT authentication -- there are no passwords in this
    demo. Every operation that matters (authorize, re-enrolment over an
    existing voiceprint, reset) is gated on the voice itself.
    """
    uid = "".join(ch for ch in user_id.strip().lower().replace(" ", "_")
                  if ch.isalnum() or ch in "_-")[:40]
    if not uid:
        return _err("user_id required (letters, digits, _ or -)")
    store = _profiles()
    existing = store.get_user(uid)
    if existing is None:
        store.create_user(uid, display_name.strip()[:60] or uid)
        if seed_history:
            store.seed_history(uid, n=40)
    _state["user_id"] = uid
    u = store.get_user(uid)
    return {"user_id": u.user_id, "display_name": u.display_name,
            "enrolled": u.enrolled, "n_enroll": u.n_enroll,
            "n_real": u.n_real, "n_simulated": u.n_simulated}


@app.post("/api/enroll")
async def enroll(files: list[UploadFile] = File(...)):
    """Full enrolment pipeline -- see src/auth/service.py."""
    u = _current()
    if u is None:
        return _err("Sign in first.")
    if not files or len(files) > MAX_ENROLL_CLIPS:
        return _err(f"Send between 1 and {MAX_ENROLL_CLIPS} clips.")
    blobs = []
    try:
        for f in files:
            data = await _read(f)
            _archive(u.user_id, "enroll", f.filename, data)
            blobs.append(data)
    except ValueError as exc:
        return _err(str(exc), 413)
    res = _service().enroll(u, blobs)
    return JSONResponse(res, status_code=200 if res["enrolled"] else 422)


@app.post("/api/enroll_passphrase")
async def enroll_passphrase(file: UploadFile = File(...)):
    """
    Record the challenge phrase. Whatever the user says becomes their phrase,
    transcribed and normalised; verification later is fuzzy (see
    assistant/passphrase.py) because ASR never returns the same string twice.
    """
    u = _current()
    if u is None:
        return _err("Sign in first.")
    if u.passphrase and not _service().recently_verified(u.user_id):
        return _err("A passphrase is already set. Authenticate by voice first to change it.", 403)
    try:
        data = await _read(file)
        audio = _decode(data)
    except (ValueError, signal.AudioDecodeError) as exc:
        return _err(str(exc))
    _archive(u.user_id, "passphrase", file.filename, data)
    heard = _nlu().understand(audio).transcript
    phrase = norm_phrase(heard)
    if len(phrase.split()) < 2:
        return _err(f"Heard only {heard!r}. Use a phrase of at least two "
                    f"words so it is hard to guess.")
    _profiles().set_passphrase(u.user_id, phrase)
    return {"passphrase_set": True, "heard": heard, "normalised": phrase,
            "n_words": len(phrase.split())}


#: Labels the data-collection endpoint accepts.
#:
#: "adapt"           -- genuine speech through THIS capture path, for closing
#:                      the L3 capture-domain gap.
#: "live"/"playback" -- the paired corpus L2 needs. The pairing is the whole
#:                      point: the previous liveness experiment reached 100%
#:                      accuracy by learning that live clips were iPhone .m4a
#:                      and playback clips were MacBook .wav, i.e. it
#:                      classified the RECORDING DEVICE, not liveness. Both
#:                      members of a pair must come from one microphone in one
#:                      session, which is why the UI records them back to back
#:                      rather than trusting anyone to remember.
CAPTURE_LABELS = ("adapt", "live", "playback")


@app.post("/api/capture")
async def capture(file: UploadFile = File(...), label: str = Form("adapt")):
    """
    Archive a training clip and do nothing else.

    Deliberately runs no models: no ASR, no Groq call, no decision. Collecting
    a corpus should not cost rate limit or wall-clock time, and a capture that
    fails because an API was throttled is a capture lost.
    """
    u = _current()
    if u is None:
        return _err("Sign in first.")
    if label not in CAPTURE_LABELS:
        return _err(f"label must be one of {CAPTURE_LABELS}")
    data = await file.read()
    path = _archive(u.user_id, label, file.filename, data, force=True)
    return {"saved": bool(path), "path": path, "label": label,
            "bytes": len(data), "counts": _capture_counts(u.user_id)}


def _capture_counts(user_id: str) -> dict:
    out = {}
    for label in CAPTURE_LABELS:
        d = CAPTURE_DIR / user_id / label
        out[label] = len(list(d.glob("*"))) if d.exists() else 0
    return out


@app.get("/api/captures")
async def captures():
    u = _current()
    if u is None:
        return {"counts": {k: 0 for k in CAPTURE_LABELS}}
    return {"counts": _capture_counts(u.user_id), "user_id": u.user_id}


@app.post("/api/reset")
async def reset():
    """
    Clear this user's voiceprint. History is kept.

    Allowed only within REVERIFY_WINDOW_MIN minutes of an AUTHENTICATED
    verification by this user. Otherwise anyone who selects the account could
    erase the owner's voice and enrol their own.
    """
    u = _current()
    if u is None:
        return _err("Sign in first.")
    if u.enrolled and not _service().recently_verified(u.user_id):
        _profiles().log_event("reset_blocked", "warning", user_id=u.user_id)
        return _err(f"Resetting a voiceprint requires an AUTHENTICATED voice check "
                    f"in the last {REVERIFY_WINDOW_MIN} minutes.", 403)
    _profiles().clear_template(u.user_id)
    _profiles().log_event("template_reset", "info", user_id=u.user_id)
    return {"reset": True}


@app.get("/api/audio/{name}")
async def audio(name: str):
    """Serve a synthesised reply. Name is constrained to our own files."""
    p = AUDIO_DIR / Path(name).name
    if not p.exists() or p.suffix != ".wav":
        return _err("not found", 404)
    return FileResponse(p, media_type="audio/wav")


@app.get("/api/history")
async def history(n: int = 20):
    """The audit trail for the signed-in user: attempts and security events."""
    u = _current()
    if u is None:
        return _err("Sign in first.")
    n = max(1, min(int(n), 200))
    return {"attempts": _profiles().recent_attempts(u.user_id, n),
            "events": _profiles().recent_events(u.user_id, n)}


@app.get("/api/security_summary")
async def security_summary(n: int = 50):
    """Administrator summary of the audit trail. Optional LLM phrasing over
    structured records only (no audio, embeddings or transcripts); a
    deterministic summary when the LLM is unavailable."""
    u = _current()
    if u is None:
        return _err("Sign in first.")
    n = max(1, min(int(n), 200))
    from ..assistant.security_summary import summarise
    return summarise(_assistant(), _profiles().recent_attempts(u.user_id, n),
                     _profiles().recent_events(u.user_id, n))


# ---------------------------------------------------------- authorization --
def _layer_scores(u, a: signal.SignalAnalysis, transcript: str | None, amount, history):
    """Raw score per layer. None = unavailable, never a guess."""
    sim = _service().similarity(u, a)
    ctx = None
    if transcript is not None:
        ctx = _l4().score(transcript, amount=amount, history=history)
    raw = {"L1": sim, "L2": a.l2, "L3": a.l3,
           "L4": ctx.normality if ctx is not None else None}
    return raw, ctx


def _log(u, rid: str, kind: str, decision, raw: dict,
         a: signal.SignalAnalysis | None, ms: float):
    layers = {e.layer_id: {"raw": e.raw_score, "llr": e.llr} for e in decision.evidence}
    layers["inputs"] = {k: v for k, v in (decision.features or {}).items()}
    store = _profiles()
    store.log_attempt(
        request_id=rid, user_id=u.user_id, kind=kind, verdict=decision.verdict,
        outcome=decision.outcome, fused_llr=decision.fused_llr, stake=None,
        layers=layers, reasons=decision.reasons,
        integrity=decision.integrity or {},
        audio_sha256=a.decoded.sha256 if a is not None and a.integrity.usable else "",
        fingerprint=a.embedding if a is not None and a.integrity.usable else None,
        processing_ms=ms)
    sev = {"replay_detected": "critical", "synthetic_suspected": "critical",
           "playback_suspected": "warning", "manipulation_suspected": "warning",
           "model_failure": "critical", "challenge_failed": "warning",
           "fusion_rejected": "warning"}
    for r in decision.rules:
        if r.get("fired") and r.get("event"):
            store.log_event(r["event"], sev.get(r["event"], "info"), user_id=u.user_id,
                            request_id=rid, detail={"rule": r["rule"], "detail": r["detail"]})


def _meta(a: signal.SignalAnalysis | None, t0: float, capture: str = "") -> dict:
    return {
        "duration_s": (len(a.audio) / SAMPLE_RATE) if a is not None else 0.0,
        "latency_ms": (a.timings_ms.get("L3", 0.0) if a is not None else 0.0),
        "timings_ms": (a.timings_ms if a is not None else {}),
        "processing_ms": (datetime.utcnow().timestamp() - t0) * 1000,
        "aasist_variant": signal.aasist_variant(),
        "calibration": _models.get("cals_source"),
        "capture": capture,
    }


@app.post("/api/authorize")
async def authorize(file: UploadFile = File(...),
                     speak: bool = Form(True)):
    """
    One utterance in, one verdict out. The decision is the trained fusion
    model's, behind the deterministic safeguards in risk/assessment.py; there
    is no strictness setting and no amount-dependent threshold. The spoken
    amount is still extracted -- it is read back to the user and feeds L4's
    behavioural check -- but it does not move the bar.
    """
    t0 = datetime.utcnow().timestamp()
    u = _current()
    if u is None or not u.enrolled:
        return _err("Sign in and enrol a voice first.")
    try:
        data = await _read(file)
        a = _service().analyse(data)
    except ValueError as exc:   # includes AudioDecodeError
        return _err(str(exc))
    capture = _archive(u.user_id, "authorize", file.filename, data)

    replay = _service().replay(a)
    # ASR and the LLM-backed layer only run on usable audio: a transcript of
    # noise is not a request.
    understanding = _nlu().understand(a.audio) if a.integrity.usable else None
    transcript = understanding.transcript if understanding else None
    amount = understanding.amount if understanding else None
    raw, ctx = _layer_scores(u, a, transcript, amount, u.history)
    decision = _assessor().assess(raw, l3_orig=a.l3_orig, integrity=a.integrity,
                                  replay=replay, model_errors=a.model_errors)

    rid = uuid.uuid4().hex[:10]
    chal = None
    if RiskAssessor.can_challenge(decision, rounds_done=0):
        chal = _challenges().issue(u.user_id, decision.this_utterance_llr, rid, rounds=1)

    reply = _composer().compose(decision, recipient=ctx.intent.recipient if ctx else "",
                                transcript=transcript or "",
                                speak=speak, request_id=rid,
                                has_passphrase=bool(u.passphrase),
                                spoken_amount=amount,
                                action=ctx.intent.action if ctx else "",
                                challenge_prompt=chal.prompt if chal else "")

    if understanding is not None:
        _profiles().record(u.user_id, amount=amount,
                           recipient=ctx.intent.recipient if ctx else "",
                           action=ctx.intent.action if ctx else "", transcript=transcript or "",
                           outcome=decision.outcome, fused_llr=decision.fused_llr,
                           simulated=False)
    _log(u, rid, "authorize", decision, raw, a, (datetime.utcnow().timestamp() - t0) * 1000)

    out = decision.to_dict()
    out["request_id"] = rid
    out["challenge"] = chal.public() if chal else None
    out["features"] = decision.features
    out["fusion_features"] = _fusion().features
    out["this_utterance_llr"] = decision.this_utterance_llr
    out["understanding"] = understanding.to_dict() if understanding else {"transcript": "", "asr_available": None}
    out["spoken_amount"] = amount
    out["stake"] = None
    out["context"] = ctx.to_dict() if ctx else None
    out["assistant"] = reply.to_dict()
    out["user"] = {"user_id": u.user_id, "display_name": u.display_name,
                   "n_real": u.n_real, "n_simulated": u.n_simulated}
    out["meta"] = _meta(a, t0, capture)
    return out


@app.post("/api/challenge")
async def challenge(file: UploadFile = File(...),
                    challenge_id: str = Form(""),
                    amount: float = Form(0.0),
                    prior_llr: float = Form(0.0),
                    speak: bool = Form(True)):
    """
    Second-utterance re-verification, the action behind the CHALLENGE outcome.

    The user must speak the random digits issued with the challenge (and their
    passphrase, if one is enrolled). The new utterance is scored by the same
    layers and its evidence is ADDED to the evidence from the first. That is
    not an ad-hoc bonus: calibrated LLRs are log-odds, so accumulating
    independent evidence is a sum -- the same rule the engine uses to combine
    layers, applied across time. (Now: the fused LLRs of the utterances are
    AVERAGED, which does not over-count two correlated samples of the same
    voice the way a sum would.)

    The prior evidence comes from the SERVER-SIDE pending challenge. The `amount` and `prior_llr` form fields are still accepted
    so older clients do not break, but they are ignored: trusting them let
    any client approve itself by posting prior_llr=100.
    """
    t0 = datetime.utcnow().timestamp()
    u = _current()
    if u is None or not u.enrolled:
        return _err("Sign in and enrol a voice first.")
    pending = _challenges().take(u.user_id, challenge_id or None)
    if pending is None:
        return _err("No challenge is pending (it may have expired). Make the request again.", 409)
    try:
        data = await _read(file)
        a = _service().analyse(data)
    except ValueError as exc:
        return _err(str(exc))
    _archive(u.user_id, "challenge", file.filename, data)

    replay = _service().replay(a)
    understanding = _nlu().understand(a.audio) if a.integrity.usable else None
    heard = understanding.transcript if understanding else ""
    digits = ChallengeBook.check(pending.digits, heard)
    phrase = verify_passphrase(u.passphrase, heard)
    ok = digits.matched and (phrase.matched or not phrase.enrolled)
    detail = (f"expected digits {pending.digits}, heard {digits.heard_digits or 'none'}"
              + (f"; passphrase {'matched' if phrase.matched else 'not matched'}"
                 if phrase.enrolled else ""))

    # L4 is not re-run: the request was assessed with the first utterance,
    # and the challenge utterance is digits, not a request.
    raw, _ = _layer_scores(u, a, None, None, u.history)
    priors = list(pending.prior_llr)
    decision = _assessor().assess(
        raw, l3_orig=a.l3_orig, integrity=a.integrity, replay=replay,
        model_errors=a.model_errors, prior_llrs=priors,
        challenge_ok=ok if a.integrity.usable else None,
        challenge_detail=detail if not ok else "", rounds_done=pending.rounds)

    rid = uuid.uuid4().hex[:10]
    nxt = None
    if decision.verdict == INSUFFICIENT:
        # Nothing was learned from this utterance: re-issue the same round.
        nxt = _challenges().issue(u.user_id, priors, pending.request_id, rounds=pending.rounds)
    elif RiskAssessor.can_challenge(decision, rounds_done=pending.rounds):
        nxt = _challenges().issue(u.user_id, priors + [decision.this_utterance_llr],
                                  pending.request_id, rounds=pending.rounds + 1)

    reply = _composer().compose(decision, transcript=heard, speak=speak, request_id=rid,
                                has_passphrase=bool(u.passphrase),
                                challenge_prompt=nxt.prompt if nxt else "")
    _log(u, rid, "challenge", decision, raw, a, (datetime.utcnow().timestamp() - t0) * 1000)

    out = decision.to_dict()
    out["request_id"] = rid
    out["is_challenge_response"] = True
    out["challenge"] = nxt.public() if nxt else None
    out["challenge_check"] = digits.to_dict()
    out["passphrase"] = phrase.to_dict()
    out["prior_llr"] = priors
    out["this_utterance_llr"] = decision.this_utterance_llr
    out["features"] = decision.features
    out["fusion_features"] = _fusion().features
    out["understanding"] = understanding.to_dict() if understanding else {"transcript": ""}
    out["context"] = None
    out["assistant"] = reply.to_dict()
    out["meta"] = _meta(a, t0)
    return out


PAGE = r"""
<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>SecureVoice</title>
<style>
:root{
  --bg:#0f1117; --panel:#171a23; --panel2:#1e222d; --line:#2a2f3d;
  --tx:#e7e9ee; --dim:#9aa2b4; --faint:#6b7386;
  --ok:#35c88f; --bad:#ff6b6b; --warn:#f5a524; --acc:#5b8def;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--tx);
  font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:28px 20px 60px}
header{display:flex;align-items:baseline;gap:12px;margin-bottom:6px}
h1{font-size:21px;margin:0;letter-spacing:-.3px}
.sub{color:var(--dim);font-size:13px;margin-bottom:24px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media(max-width:860px){.grid{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:18px;margin-bottom:16px}
.card h2{font-size:11px;letter-spacing:.09em;text-transform:uppercase;color:var(--faint);margin:0 0 14px}
button{font:inherit;font-weight:500;padding:9px 14px;border-radius:8px;border:1px solid var(--line);
  background:var(--panel2);color:var(--tx);cursor:pointer;transition:.15s}
button:hover:not(:disabled){border-color:var(--acc);color:#fff}
button:disabled{opacity:.4;cursor:not-allowed}
button.primary{background:var(--acc);border-color:var(--acc);color:#fff}
button.rec{background:var(--bad);border-color:var(--bad);color:#fff}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.status{color:var(--dim);font-size:13px;margin-top:10px}
input[type=range]{width:100%;accent-color:var(--acc)}
.amt{font-size:26px;font-weight:600;letter-spacing:-.5px}
.muted{color:var(--faint);font-size:12px}
/* verdict */
.verdict{border-radius:12px;padding:18px 20px;margin-bottom:16px;border:1px solid;display:flex;
  justify-content:space-between;align-items:center;gap:16px;flex-wrap:wrap}
.v-ALLOW{background:rgba(53,200,143,.09);border-color:rgba(53,200,143,.35)}
.v-CHALLENGE{background:rgba(245,165,36,.09);border-color:rgba(245,165,36,.35)}
.v-DENY{background:rgba(255,107,107,.09);border-color:rgba(255,107,107,.35)}
.v-label{font-size:23px;font-weight:700;letter-spacing:-.4px}
.v-ALLOW .v-label{color:var(--ok)} .v-CHALLENGE .v-label{color:var(--warn)} .v-DENY .v-label{color:var(--bad)}
.v-sum{color:var(--dim);font-size:13px;max-width:560px}
/* evidence */
.ev{border:1px solid var(--line);border-radius:10px;padding:13px 14px;margin-bottom:10px;background:var(--panel2)}
.ev.off{opacity:.45}
.ev-top{display:flex;justify-content:space-between;gap:10px;align-items:baseline}
.ev-name{font-weight:600}
.ev-model{color:var(--faint);font-size:11.5px;margin-top:1px}
.ev-threat{color:var(--dim);font-size:12px;margin-top:7px}
.ev-threat b{color:var(--tx);font-weight:500}
.llr{font-variant-numeric:tabular-nums;font-weight:700;font-size:15px}
.pos{color:var(--ok)} .neg{color:var(--bad)} .neu{color:var(--faint)}
.bar{height:7px;background:var(--line);border-radius:4px;margin-top:9px;position:relative;overflow:hidden}
.bar i{position:absolute;top:0;bottom:0;left:50%;background:var(--ok);border-radius:4px}
.bar i.n{background:var(--bad)}
.mid{position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:var(--faint);opacity:.6}
.reading{font-size:12px;color:var(--dim);margin-top:7px}
/* scale */
.scale{position:relative;height:60px;margin:18px 0 6px}
.track{position:absolute;top:26px;left:0;right:0;height:6px;background:var(--line);border-radius:3px}
.zone{position:absolute;top:26px;height:6px;border-radius:3px}
.tick{position:absolute;top:12px;width:2px;height:34px;border-radius:1px}
.tlabel{position:absolute;top:-2px;font-size:10.5px;color:var(--faint);transform:translateX(-50%);white-space:nowrap}
.marker{position:absolute;top:6px;width:3px;height:46px;background:#fff;border-radius:2px;box-shadow:0 0 0 3px var(--panel)}
.mlabel{position:absolute;top:50px;font-size:11px;font-weight:600;transform:translateX(-50%);white-space:nowrap}
/* derivation */
.deriv{font:12px/1.85 ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--dim);
  background:#12141b;border:1px solid var(--line);border-radius:8px;padding:12px 14px;overflow-x:auto}
.deriv div:last-child,.deriv div:nth-last-child(2){color:var(--tx)}
details summary{cursor:pointer;color:var(--dim);font-size:12.5px;margin-bottom:8px}
.tag{display:inline-block;font-size:10.5px;padding:2px 7px;border-radius:20px;
  background:var(--panel2);border:1px solid var(--line);color:var(--dim);margin-left:6px}
</style></head><body><div class="wrap">

<header><h1>SecureVoice</h1><span class="tag" id="variant">loading…</span></header>
<div class="sub">Continuous voice authorization. Four evidence layers, one trained fusion model, thresholds validated on held-out data.</div>

<div class="card">
  <h2>Account</h2>
  <div class="row">
    <select id="uSel"><option value="">— new user —</option></select>
    <input id="uNew" placeholder="new user id" style="width:150px">
    <button id="bLogin" class="primary">Sign in</button>
  </div>
  <div class="status" id="sUser">Not signed in.</div>
</div>

<div class="grid">
  <div class="card">
    <h2>Enrolment</h2>
    <div class="row">
      <button id="bRec" disabled>Record clip</button>
      <button id="bEnrol" class="primary" disabled>Enrol (0)</button>
      <button id="bPhrase" disabled>Passphrase</button>
      <button id="bReset">Reset</button>
    </div>
    <div class="status" id="sEnrol">Sign in first.</div>
    <div class="muted">Record 4–5 clips of 6 s, speaking continuously (a sentence, then a few numbers). At least 10 s of speech in total is required.</div>
    <div class="status" id="sPhrase"></div>
  </div>

  <div class="card">
    <h2>Request</h2>
    <div class="row">
      <button id="bTest" class="primary" disabled>Speak</button>
      <select id="dur">
        <option value="6">6 s</option>
        <option value="8" selected>8 s</option>
        <option value="12">12 s</option>
        <option value="20">20 s</option>
      </select>
      <label class="muted">or <input type="file" id="up" accept="audio/*" disabled></label>
    </div>
    <div class="status" id="sTest"></div>
  </div>
</div>

<div id="out" style="display:none">

  <div class="verdict" id="verdict">
    <div>
      <div class="muted" style="margin-bottom:2px">L5 · Safeguards + trained fusion decide</div>
      <div class="v-label" id="vLabel"></div>
      <div class="v-sum" id="vSum"></div>
    </div>
    <div style="text-align:right">
      <div class="muted">fused evidence</div>
      <div class="llr" id="vLlr" style="font-size:24px"></div>
    </div>
  </div>

  <div class="card" id="replyCard" style="display:none">
    <h2>Assistant</h2>
    <div id="replyText" style="font-size:16px;line-height:1.6"></div>
    <audio id="replyAudio" controls style="width:100%;margin-top:12px;display:none"></audio>
    <div class="row" id="chalRow" style="display:none;margin-top:12px">
      <button id="bChal" class="primary">Answer challenge</button>
    </div>
    <div class="status" id="sChal"></div>
  </div>

  <div class="card" id="heardCard">
    <h2>Request understood</h2>
    <div id="heard"></div>
  </div>

  <div class="card">
    <h2>Evidence · layers 1–4</h2>
    <div id="evs"></div>
  </div>

  <div class="card">
    <h2>L5 · Risk policy</h2>
    <div class="ev" style="margin-bottom:6px">
      <div class="ev-top">
        <div><div class="ev-name">L5 · Risk policy</div>
        <div class="ev-model">Deterministic safeguards first, then the fused LLR against two validated thresholds</div></div>
        <div class="llr" id="l5Out"></div>
      </div>
      <div class="reading" id="l5Read"></div>
      <div class="reading" id="rawOut" style="font-family:ui-monospace,monospace;font-size:12px"></div>
    </div>
    <div class="scale" id="scale"></div>
    <details style="margin-top:14px">
      <summary>How the thresholds were derived</summary>
      <div class="deriv" id="deriv"></div>
      <div class="muted" style="margin-top:10px;line-height:1.6">
        A logistic-regression fusion over the inputs listed under "model outputs", trained on
        ASVspoof 2019 LA dev speakers and evaluated on unseen speakers and attacks
        (results/fusion_experiment.json). A model marked "comparison only" is computed and
        shown but does not affect the decision. Replay, unusable audio, wrong challenge digits
        and model failure are handled by deterministic safeguards that the fused score cannot override.
      </div>
    </details>
  </div>

  <div class="card" id="ctxCard" style="display:none">
    <h2>Context detail</h2>
    <div id="ctxBody"></div>
  </div>
</div>

<script>
const $=id=>document.getElementById(id);
let clips=[];
const fmt=n=>'₹'+Math.round(n).toLocaleString('en-IN');

async function rec(sec=4){
  // Echo cancellation, noise suppression and auto gain control are ON by
  // default in every browser. They are aggressive DSP, and this is forensic
  // audio: L3 asks whether a real vocal tract produced this waveform, so
  // handing it a signal that has already been spectrally reshaped is exactly
  // the wrong input. Measured effect of simulating them on a clip that scores
  // P(synthetic)=0.000000 raw: 0.029 with both applied -- a 75x push toward a
  // false "synthetic" verdict, on genuine speech.
  const st=await navigator.mediaDevices.getUserMedia({audio:{
    echoCancellation:false, noiseSuppression:false, autoGainControl:false}});
  return new Promise(res=>{let c=[];const m=new MediaRecorder(st);
    m.ondataavailable=e=>c.push(e.data);
    m.onstop=()=>{st.getTracks().forEach(t=>t.stop());res(new Blob(c,{type:'audio/webm'}))};
    m.start();setTimeout(()=>m.stop(),sec*1000);});
}
function countdown(el,btn,s,txt){btn.classList.add('rec');let n=s;el.textContent=`${txt} ${n}s…`;
  const t=setInterval(()=>{n--;n>0?el.textContent=`${txt} ${n}s…`:(clearInterval(t),btn.classList.remove('rec'))},1000);}

let USER=null, LAST=null;

function paintUser(u){
  USER=u;
  if(!u){$('sUser').textContent='Not signed in.';return;}
  const hist=[]; if(u.n_real)hist.push(u.n_real+' real');
  if(u.n_simulated)hist.push(u.n_simulated+' simulated');
  $('sUser').innerHTML=`Signed in as <b>${u.display_name}</b>. `+
    (u.enrolled?`Voiceprint enrolled (${u.n_enroll} clips).`:'No voiceprint yet — enrol below.')+
    (hist.length?` History: ${hist.join(' + ')} transactions.`:'');
  $('bRec').disabled=false;$('bPhrase').disabled=false;
  $('bEnrol').disabled=clips.length===0;
  $('bTest').disabled=!u.enrolled; $('up').disabled=!u.enrolled;
  $('sEnrol').textContent=u.enrolled?`Enrolled with ${u.n_enroll} clip(s).`:'Not enrolled.';
}

$('bLogin').onclick=async()=>{
  const id=($('uNew').value||$('uSel').value||'').trim();
  if(!id){$('sUser').textContent='Pick an existing user or type a new id.';return;}
  $('sUser').textContent='Signing in…';
  const fd=new FormData();fd.append('user_id',id);fd.append('display_name',id);
  const j=await(await fetch('/api/login',{method:'POST',body:fd})).json();
  if(j.error){$('sUser').textContent=j.error;return;}
  clips=[];$('bEnrol').textContent='Enrol (0)';
  paintUser(j);
  const c=await(await fetch('/api/config')).json();
  $('uSel').innerHTML='<option value="">— new user —</option>'+
    c.users.map(u=>`<option value="${u.user_id}" ${u.user_id===j.user_id?'selected':''}>${u.display_name}</option>`).join('');
  $('uNew').value='';
};

$('bRec').onclick=async()=>{$('bRec').disabled=true;
  countdown($('sEnrol'),$('bRec'),6,'Recording — speak continuously');
  clips.push(await rec(6));
  $('sEnrol').textContent=`${clips.length} clip(s) recorded.`+(clips.length<4?' Record 4–5 clips for a reliable voiceprint.':'');
  $('bEnrol').textContent=`Enrol (${clips.length})`;$('bEnrol').disabled=false;$('bRec').disabled=false;};

$('bPhrase').onclick=async()=>{
  $('bPhrase').disabled=true;
  countdown($('sPhrase'),$('bPhrase'),5,'Say your passphrase —');
  const blob=await rec(5);
  $('sPhrase').textContent='Transcribing…';
  const fd=new FormData();fd.append('file',blob,'phrase.webm');
  const j=await(await fetch('/api/enroll_passphrase',{method:'POST',body:fd})).json();
  $('bPhrase').disabled=false;
  $('sPhrase').textContent=j.error?j.error:`Passphrase set (${j.n_words} words): “${j.heard}”`;
};

$('bEnrol').onclick=async()=>{const fd=new FormData();
  clips.forEach((b,i)=>fd.append('files',b,`e${i}.webm`));
  $('sEnrol').textContent='Enrolling…';
  const j=await(await fetch('/api/enroll',{method:'POST',body:fd})).json();
  // Per-clip feedback: which clips were kept, and why any were refused.
  const why=(j.clips||[]).filter(c=>!c.accepted).map(c=>`clip ${c.index+1}: ${c.reason}`);
  clips=[];$('bEnrol').textContent='Enrol (0)';$('bEnrol').disabled=true;
  if(!j.enrolled){$('sEnrol').textContent=(j.error||'Enrolment failed.')+(why.length?' — '+why.join('; '):'');return;}
  $('sEnrol').textContent=`${j.mode==='update'?'Voiceprint updated':'Enrolled'} with ${j.n_samples} clip(s)`+
    (j.n_template_samples&&j.n_template_samples!==j.n_samples?` (${j.n_template_samples} in voiceprint)`:'')+'.'+
    (why.length?' Not used — '+why.join('; '):'');
  $('bTest').disabled=false;$('up').disabled=false;};

$('bReset').onclick=async()=>{
  const r=await fetch('/api/reset',{method:'POST'});const j=await r.json();
  if(j.error){$('sEnrol').textContent=j.error;return;}
  clips=[];
  $('sEnrol').textContent='Not enrolled.';$('bEnrol').textContent='Enrol (0)';$('bEnrol').disabled=true;
  $('bTest').disabled=true;$('up').disabled=true;$('out').style.display='none';};

$('bTest').onclick=async()=>{$('bTest').disabled=true;
  const secs=+$('dur').value;
  countdown($('sTest'),$('bTest'),secs,'Recording');
  await send(await rec(secs),'req.webm');$('bTest').disabled=false;};
$('up').onchange=e=>{if(e.target.files[0])send(e.target.files[0],e.target.files[0].name)};

async function send(blob,name){
  $('sTest').textContent='Transcribing and analysing…';
  const fd=new FormData();fd.append('file',blob,name);
  const j=await(await fetch('/api/authorize',{method:'POST',body:fd})).json();
  if(j.error){$('sTest').textContent=j.error;return;}
  $('sTest').textContent='';LAST=j;render(j);
}

// The CHALLENGE outcome, acted on: a second utterance whose calibrated
// evidence is ADDED to the first (log-odds accumulate). The amount is carried
// over server-side so the challenge cannot be used to restate a smaller one.
$('bChal').onclick=async()=>{
  $('bChal').disabled=true;
  countdown($('sChal'),$('bChal'),6,'Listening');
  const blob=await rec(6);
  $('sChal').textContent='Re-verifying…';
  // Only the challenge id is sent: the stake and prior evidence are held by
  // the server, so a client cannot raise its own confidence.
  const fd=new FormData();fd.append('file',blob,'chal.webm');
  fd.append('challenge_id',(LAST.challenge||{}).challenge_id||'');
  const j=await(await fetch('/api/challenge',{method:'POST',body:fd})).json();
  $('bChal').disabled=false;
  if(j.error){$('sChal').textContent=j.error;return;}
  const pw=j.passphrase||{}, cc=j.challenge_check||{};
  const pwMsg=pw.enrolled
    ? (pw.matched?'Passphrase matched. ':`Passphrase failed — heard “${pw.heard}”. `)
    : '';
  const dMsg=cc.expected?(cc.matched?'Digits matched. ':`Digits not matched — heard “${cc.heard_digits||'nothing'}”. `):'';
  LAST=j;render(j,true);
  $('sChal').textContent=dMsg+pwMsg+`Total confidence now ${j.fused_llr>=0?'+':''}${j.fused_llr.toFixed(2)}.`+
    (j.challenge?` Next: say “${j.challenge.prompt}”.`:'');
};

function render(j,isChallenge){
  $('out').style.display='block';

  // ---- assistant reply -----------------------------------------------------
  const a=j.assistant||{};
  if(a.text){
    $('replyCard').style.display='block';
    $('replyText').textContent='“'+a.text+'”';
    const au=$('replyAudio');
    if(a.audio_url){au.src=a.audio_url;au.style.display='block';au.play().catch(()=>{});}
    else{au.style.display='none';}

    // The challenge button appears only when the server actually issued a
    // challenge; a CHALLENGE-coloured "re-record" verdict has none.
    $('chalRow').style.display=j.challenge?'flex':'none';
    $('sChal').textContent=j.challenge?`Say: “${j.challenge.prompt}”`:'';
  } else {$('replyCard').style.display='none';}

  // ---- layer 4 detail ------------------------------------------------------
  const c=j.context;
  if(c && c.normality!=null){
    const it=c.intent||{};
    const sig=(v,label,note)=>v==null
      ? `<div class="ev off"><div class="ev-name">${label}</div><div class="reading">unavailable</div></div>`
      : `<div class="ev"><div class="ev-top"><div class="ev-name">${label}</div>
         <div class="llr ${v>0.7?'pos':v<0.4?'neg':'neu'}">${v.toFixed(3)}</div></div>
         <div class="reading">${note}</div></div>`;
    $('ctxCard').style.display='block';
    $('ctxBody').innerHTML=
      `<div class="muted" style="margin-bottom:12px">Three signals, multiplied → <b>${c.normality.toFixed(3)}</b></div>`+
      sig(c.s_injection,'Prompt injection <span class="ev-model">Prompt Guard 2</span>',
          c.injection_prob==null?'':'P(injection) = '+c.injection_prob.toFixed(4))+
      sig(c.s_semantic,'Social engineering <span class="ev-model">gpt-oss-120b</span>',
          it.available?`urgency ${it.urgency.toFixed(2)} · secrecy ${it.secrecy.toFixed(2)} · authority ${it.authority.toFixed(2)} · coercion ${it.coercion.toFixed(2)}`:'')+
      sig(c.s_behaviour,'Behavioural fit <span class="ev-model">user history</span>',
          (c.behaviour_detail&&c.behaviour_detail.n_history)
            ? `vs ${c.behaviour_detail.n_history} past transactions (median ${fmt(c.behaviour_detail.median_amount)})`+
              (c.behaviour_detail.amount_z!=null?` · this amount is ${c.behaviour_detail.amount_z.toFixed(1)}σ above typical`:'')
            : (c.behaviour_detail&&c.behaviour_detail.reason)||'')+
      (it.summary?`<div class="muted" style="margin-top:10px">Parsed intent: <b>${it.action}</b>`+
        (it.recipient?` → <b>${it.recipient}</b>`:'')+`. ${it.summary.replace(/</g,'&lt;')}</div>`:'')+
      `<div class="muted" style="margin-top:8px">Behavioural history is partly synthetic in this demo.</div>`;
  } else {$('ctxCard').style.display='none';}

  // what the system heard
  const u=j.understanding||{};
  const detected=u.amount!=null;
  const lv=(j.stake&&j.stake.level)||'';
  const lvColor={Minimal:'var(--faint)',Low:'var(--ok)',Moderate:'var(--warn)',
                 High:'var(--bad)',Critical:'var(--bad)'}[lv]||'var(--dim)';
  $('heard').innerHTML=`
    <div style="font-size:16px;line-height:1.6;margin-bottom:14px">
      ${u.transcript?('“'+u.transcript.replace(/</g,'&lt;')+'”')
        :'<span class="muted">'+(u.asr_available===false?'Transcription unavailable':'(nothing transcribed)')+'</span>'}
    </div>
    <div class="row" style="gap:30px;align-items:baseline">
      <div><div class="muted">amount heard</div>
        <div style="font-size:19px;font-weight:600">${j.spoken_amount!=null?fmt(j.spoken_amount):'—'}</div></div>
      <div><div class="muted">action</div>
        <div style="font-size:13px;font-weight:500">${(j.context&&j.context.intent&&j.context.intent.action)||'—'}</div></div>
    </div>
    ${(u.candidates||[]).filter(c=>c.rejected_because).map(c=>
      `<div class="muted" style="margin-top:10px">Ignored “${c.source_text}” — ${c.rejected_because}.</div>`).join('')}
    ${u.note?`<div class="muted" style="margin-top:8px">${u.note}</div>`:''}
    ${j.integrity?`<div class="muted" style="margin-top:8px">Audio: ${j.integrity.quality} · `+
      `${j.integrity.speech_s.toFixed(1)} s speech · ${j.integrity.snr_db.toFixed(0)} dB speech-to-background`+
      ((j.integrity.problems||[]).concat(j.integrity.flags||[]).length?
        ' · '+(j.integrity.problems||[]).concat(j.integrity.flags||[]).join('; '):'')+`</div>`:''}
`;

  $('verdict').className='verdict v-'+j.outcome;
  $('vLabel').textContent=j.verdict||j.outcome;
  $('vSum').textContent=j.summary;
  const l=$('vLlr');l.textContent=(j.fused_llr>=0?'+':'')+j.fused_llr.toFixed(2);
  l.className='llr '+(j.fused_llr>0?'pos':j.fused_llr<0?'neg':'neu');

  // evidence cards
  $('evs').innerHTML=j.evidence.map(e=>{
    if(!e.available) return `<div class="ev off"><div class="ev-top">
      <div><div class="ev-name">${e.layer_id} · ${e.name}</div>
      <div class="ev-model">${e.threat}</div></div>
      <div class="llr neu">—</div></div></div>`;
    const mag=Math.min(Math.abs(e.llr)/5,1)*50, neg=e.llr<0;
    return `<div class="ev"><div class="ev-top">
      <div><div class="ev-name">${e.layer_id} · ${e.name}</div>
      <div class="ev-model">${e.threat}</div></div>
      <div class="llr ${e.llr>0?'pos':e.llr<0?'neg':'neu'}">${e.llr>=0?'+':''}${e.llr.toFixed(2)}</div></div>
      <div class="bar"><span class="mid"></span>
        <i class="${neg?'n':''}" style="${neg?`right:50%;width:${mag}%;left:auto`:`left:50%;width:${mag}%`}"></i></div>
      <div class="reading">${e.reading}</div></div>`;
  }).join('');

  // scale
  const lo=Math.min(j.thresholds.tau_deny,j.fused_llr)-2, hi=Math.max(j.thresholds.tau_allow,j.fused_llr)+2;
  const P=v=>((v-lo)/(hi-lo))*100;
  const pd=P(j.thresholds.tau_deny), pa=P(j.thresholds.tau_allow), pf=P(j.fused_llr);
  $('scale').innerHTML=`<div class="track"></div>
    <div class="zone" style="left:0;width:${pd}%;background:rgba(255,107,107,.32)"></div>
    <div class="zone" style="left:${pd}%;width:${pa-pd}%;background:rgba(245,165,36,.32)"></div>
    <div class="zone" style="left:${pa}%;right:0;background:rgba(53,200,143,.32)"></div>
    <div class="tick" style="left:${pd}%;background:var(--bad)"></div>
    <div class="tlabel" style="left:${pd}%">deny ${j.thresholds.tau_deny.toFixed(2)}</div>
    <div class="tick" style="left:${pa}%;background:var(--ok)"></div>
    <div class="tlabel" style="left:${pa}%">allow ${j.thresholds.tau_allow.toFixed(2)}</div>
    <div class="marker" style="left:${pf}%"></div>
    <div class="mlabel" style="left:${pf}%">evidence ${j.fused_llr>=0?'+':''}${j.fused_llr.toFixed(2)}</div>`;

  const l5=$('l5Out');
  l5.textContent=j.outcome;
  l5.className='llr '+(j.outcome==='ALLOW'?'pos':j.outcome==='DENY'?'neg':'neu');
  // The bar is described by RISK LEVEL, not by the rupee stake behind it.
  // For anything the user did not actually say an amount for, the figure is
  // our own estimate, and putting it on screen invites an argument about a
  // number that only sets strictness. The full arithmetic stays one click
  // away under "How the threshold was derived".
  $('l5Read').textContent=
    `Evidence ${j.fused_llr>=0?'+':''}${j.fused_llr.toFixed(2)} vs `+
    `${j.thresholds.tau_allow.toFixed(2)} needed to allow, `+
    `${j.thresholds.tau_deny.toFixed(2)} below which it is rejected. `+
    `Thresholds fixed on validation data (FAR 1% / FRR 1%).`;

  $('deriv').innerHTML=j.derivation.map(d=>`<div>${d.replace(/</g,'&lt;')}</div>`).join('');

  const f=j.features||{}, used=j.fusion_features||[], m=j.meta||{};
  const pS=lo=>lo==null?'n/a':(1/(1+Math.exp(lo))).toFixed(3);
  const tag=k=>used.includes(k)?'fusion input':'comparison only';
  $('rawOut').innerHTML=f.cos==null?'Model outputs: not computed (stopped by a safeguard before scoring).':
    `Model outputs · ECAPA cosine ${f.cos.toFixed(3)} (${tag('cos')}) · `+
    `AASIST adapted P(spoof) ${pS(f.lo_adapt)} (${tag('lo_adapt')}) · `+
    `AASIST original P(spoof) ${pS(f.lo_orig)} (${tag('lo_orig')})`+
    (j.this_utterance_llr!=null&&isChallenge?` · this utterance ${j.this_utterance_llr>=0?'+':''}${j.this_utterance_llr.toFixed(2)}`:'')+
    `<br>Latency ${Math.round(m.processing_ms||0)} ms total`+
    Object.entries(m.timings_ms||{}).map(([k,v])=>` · ${k} ${Math.round(v)} ms`).join('');
}

fetch('/api/config').then(r=>r.json()).then(c=>{
  $('variant').textContent=c.fusion.error?('⚠ '+c.fusion.error):(c.calibrated_layers.join(', ')+' calibrated'+
    (c.assistant_available?' · assistant online':' · assistant offline'));
  $('uSel').innerHTML='<option value="">— new user —</option>'+
    c.users.map(u=>`<option value="${u.user_id}">${u.display_name}</option>`).join('');
  if(c.user){$('uSel').value=c.user.user_id;paintUser(c.user);
    if(c.has_passphrase)$('sPhrase').textContent='Passphrase enrolled.';}
});
$('uSel').onchange=()=>{if($('uSel').value)$('uNew').value='';};
</script></div></body></html>
"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return PAGE
