"""
auth/signal.py

The single scoring pipeline every path goes through: live enrolment, live
authentication, calibration fitting, and evaluation.

WHY ONE PIPELINE MATTERS
Calibration is only valid for the exact computation it was fitted on. If the
calibration tool embedded full clips while the live path trimmed silence, or
scored L3 without the level normalisation the live path applies, every LLR
the engine reads would be computed on a distribution it was never fitted to.
That mismatch is precisely what was wrong before this module existed: the L3
calibrator had been fitted on the ORIGINAL AASIST-L checkpoint and was being
applied to the DOMAIN-ADAPTED one. Here there is one function per layer, and
tools/fit_live_calibrators.py imports these same functions.
"""

from __future__ import annotations

import hashlib
import io
import time
from dataclasses import dataclass, field
from pathlib import Path

import av
import numpy as np
import torch

from ..detector.integrity import IntegrityReport, analyse as analyse_integrity, trim_silence

SAMPLE_RATE = 16000
ROOT = Path(__file__).resolve().parents[2]

#: See secure_voice_app's original note: the domain-adapted checkpoint learned
#: "quiet" as a cue for "human", so live audio is level-normalised before L3.
L3_TARGET_RMS = 0.030

_models: dict = {}


# ------------------------------------------------------------------ decode --
@dataclass
class DecodedAudio:
    audio: np.ndarray
    source_rate: int | None
    codec: str
    sha256: str


class AudioDecodeError(ValueError):
    pass


def decode(data: bytes) -> DecodedAudio:
    """Any browser/uploaded container (webm/opus, wav, m4a, flac) -> 16 kHz mono."""
    if not data:
        raise AudioDecodeError("empty upload")
    try:
        container = av.open(io.BytesIO(data))
        stream = container.streams.audio[0]
        rate, codec = stream.rate, stream.codec_context.name
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
        chunks = []
        for frame in container.decode(audio=0):
            for rf in resampler.resample(frame):
                chunks.append(rf.to_ndarray().reshape(-1))
        container.close()
    except Exception as exc:  # PyAV raises a family of FFmpeg errors
        raise AudioDecodeError(f"could not decode audio ({type(exc).__name__})") from exc
    if not chunks:
        raise AudioDecodeError("no audio frames decoded")
    audio = np.concatenate(chunks).astype(np.float32)
    # Fingerprint of the decoded PCM, quantised to 16 bit so that the same
    # recording re-wrapped in a different container still matches.
    sha = hashlib.sha256(np.clip(audio * 32767, -32768, 32767).astype(np.int16).tobytes()).hexdigest()
    return DecodedAudio(audio, rate, codec, sha)


def from_array(audio: np.ndarray) -> DecodedAudio:
    a = np.asarray(audio, dtype=np.float32)
    sha = hashlib.sha256(np.clip(a * 32767, -32768, 32767).astype(np.int16).tobytes()).hexdigest()
    return DecodedAudio(a, SAMPLE_RATE, "pcm", sha)


# ------------------------------------------------------------------ models --
def ecapa():
    if "ecapa" not in _models:
        from speechbrain.inference.speaker import EncoderClassifier
        _models["ecapa"] = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(ROOT / "models" / "ecapa"), run_opts={"device": "cpu"})
    return _models["ecapa"]


def aasist():
    """Domain-adapted checkpoint when present, else the original."""
    if "aasist" not in _models:
        from ..detector.aasist_l import AasistLDetector
        adapted = ROOT / "models" / "aasist_l_domain_adapted.pth"
        if adapted.exists():
            det = AasistLDetector(checkpoint_path=str(adapted), device="cpu")
            _models["aasist_variant"] = "domain-adapted"
        else:
            det = AasistLDetector(device="cpu")
            _models["aasist_variant"] = "original (benchmark)"
        _models["aasist"] = det
    return _models["aasist"]


def aasist_original():
    """The original benchmark checkpoint (0.99% EER on ASVspoof 2019 LA eval)."""
    if "aasist_original" not in _models:
        from ..detector.aasist_l import AasistLDetector
        _models["aasist_original"] = AasistLDetector(device="cpu")
    return _models["aasist_original"]


def liveness():
    if "liveness" not in _models:
        from ..detector.liveness_l2 import LivenessDetector
        _models["liveness"] = LivenessDetector()
    return _models["liveness"]


def aasist_variant() -> str:
    aasist()
    return _models.get("aasist_variant", "unknown")


# ------------------------------------------------------------------ layers --
def embed(audio: np.ndarray) -> np.ndarray:
    """L1 representation: ECAPA-TDNN on the speech frames only, L2-normalised."""
    with torch.no_grad():
        e = ecapa().encode_batch(torch.from_numpy(trim_silence(audio)).unsqueeze(0))
    v = e.squeeze().cpu().numpy().astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def level_normalise(audio: np.ndarray, target_rms: float = L3_TARGET_RMS) -> np.ndarray:
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < 1e-6:
        return audio
    out = audio * (target_rms / rms)
    peak = float(np.max(np.abs(out)))
    return out * (0.95 / peak) if peak > 0.95 else out


def l3_score(audio: np.ndarray) -> tuple[float, float]:
    """
    P(synthetic) from AASIST-L, live-path preprocessing. Returns (score, ms).

    AASIST-L takes a fixed 4.04 s input and the wrapper crops longer clips to
    their FIRST 4.04 s, so most of an 8 s utterance was never examined -- and
    an attacker could prepend four seconds of genuine speech to a synthetic
    request. The whole clip is now scored in 4.04 s windows at 50% overlap
    and the window probabilities are averaged. Measured against first-window
    scoring (same dev/eval split as tools/fit_live_calibrators.py): EER on
    unseen attacks unchanged (15.0% vs 15.3%), gate false alarms on held-out
    browser speech 4% -> 0% (n = 26). Averaging rather than max was chosen
    for that false-alarm rate; it does dilute a short synthetic splice, which
    a max would not.
    """
    return _windowed(aasist(), level_normalise(audio))


def l3_original_score(audio: np.ndarray) -> tuple[float, float]:
    """
    P(synthetic) from the ORIGINAL checkpoint, same windowing, no level
    normalisation (the benchmark corpus is already peak-normalised, and
    normalising it measurably hurts this checkpoint -- see the note on
    L3_TARGET_RMS). Kept separately measurable from the adapted model.
    """
    return _windowed(aasist_original(), audio)


def _windowed(det, x: np.ndarray) -> tuple[float, float]:
    n = det.nb_samp
    if len(x) <= n:
        r = det.score(x)
        return float(r.score), float(r.latency_ms)
    starts = list(range(0, len(x) - n + 1, n // 2))
    if starts[-1] != len(x) - n:
        starts.append(len(x) - n)
    rs = [det.score(x[s:s + n]) for s in starts]
    return float(np.mean([r.score for r in rs])), float(sum(r.latency_ms for r in rs))


def l2_score(audio: np.ndarray) -> tuple[float | None, str]:
    """
    P(playback), or None when the clip is outside the detector's validated
    domain. The model was fitted on 5.5 s crops; shorter clips used to be
    zero-padded to that length, and the padding alone drove every 4 s
    enrolment clip to P(playback) = 0.000 -- a result about silence, not
    liveness. Such clips are now reported as unavailable.
    """
    det = liveness()
    if not det.available:
        return None, "no liveness model fitted"
    crop = det._load()["crop"]
    if len(audio) < crop * SAMPLE_RATE:
        return None, f"clip shorter than the {crop:.1f} s the liveness model was fitted on"
    r = det.score(audio)
    return (float(r.score), "") if r.available else (None, r.note)


@dataclass
class SignalAnalysis:
    """Everything measured from the audio itself (no user, no request)."""

    decoded: DecodedAudio
    integrity: IntegrityReport
    embedding: np.ndarray | None = None
    l2: float | None = None
    l2_note: str = ""
    l3: float | None = None
    l3_orig: float | None = None
    model_errors: list = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)

    @property
    def audio(self) -> np.ndarray:
        return self.decoded.audio


def analyse(decoded: DecodedAudio, *, run_models: bool = True) -> SignalAnalysis:
    """
    Integrity first; the models run only on usable audio. Scoring a half-
    second clip would produce numbers, and numbers invite being believed.
    """
    t = time.perf_counter()
    integ = analyse_integrity(decoded.audio, source_rate=decoded.source_rate,
                              source_codec=decoded.codec)
    out = SignalAnalysis(decoded, integ, timings_ms={"integrity": (time.perf_counter() - t) * 1000})
    if not (run_models and integ.usable):
        return out
    # A model that fails leaves its field None and records why. The decision
    # engine treats missing mandatory evidence as a failure, never a pass.
    for name, fn in (("L1_embed", lambda: embed(decoded.audio)),
                     ("L2", lambda: l2_score(decoded.audio)),
                     ("L3", lambda: l3_score(decoded.audio)),
                     ("L3_orig", lambda: l3_original_score(decoded.audio))):
        t = time.perf_counter()
        try:
            r = fn()
        except Exception as exc:  # noqa: BLE001 -- reported, never swallowed silently
            out.model_errors.append(f"{name}: {type(exc).__name__}: {exc}")
            continue
        finally:
            out.timings_ms[name] = (time.perf_counter() - t) * 1000
        if name == "L1_embed":
            out.embedding = r
        elif name == "L2":
            out.l2, out.l2_note = r
        elif name == "L3":
            out.l3 = r[0]
        else:
            out.l3_orig = r[0]
    return out
