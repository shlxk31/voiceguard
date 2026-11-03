"""
detector/integrity.py

Layer 0 -- audio integrity and quality. "Is this recording usable, and is
there anything structurally wrong with it?"

WHY THIS IS A SEPARATE LAYER, AND WHY IT IS NOT A DETECTOR
Every other layer answers a question about WHO or WHAT produced the speech.
This one answers a question about the RECORDING: is there enough speech to
measure anything, is the signal clipped, is it buried in noise, and does it
contain structural anomalies (digital dropouts inside speech, an abrupt
change of background) that sometimes indicate editing.

It exists because the other layers cannot tell "I am uncertain because this
clip is bad" from "I am confident this is an attack". Without it, a noisy or
half-second clip yields a low speaker similarity and an extreme anti-spoofing
score, and the engine reads poor audio as an attack. With it, the engine can
say INSUFFICIENT AUDIO QUALITY and ask again -- which is both the honest
answer and the cheaper one for a genuine user.

WHAT IT DELIBERATELY DOES NOT DO
It never produces attack evidence on its own. A splice indicator raises a
flag that the decision engine may answer with additional verification; it
cannot reject. Signal-level heuristics for editing detection have a real
false-alarm rate on genuine browser audio (see THRESHOLDS below), and a
heuristic that can reject a genuine user would be exactly the "noise treated
as an attack" failure this layer exists to prevent.

THRESHOLDS
All thresholds are set from the measured distribution of genuine browser
captures in data/captures (see tools/fit_live_calibrators.py, which reports
this layer's false-alarm rate on them), not chosen for appearance.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np

SAMPLE_RATE = 16000
_FRAME = 400      # 25 ms
_HOP = 160        # 10 ms

#: Less net speech than this and no layer can say anything reliable: ECAPA
#: embeddings from <1 s of speech are dominated by the phonetic content, and
#: AASIST tile-repeats the clip to 4 s, scoring the repetition artifact.
MIN_SPEECH_S = 1.0
#: Below this, usable but L1 is noticeably less stable.
GOOD_SPEECH_S = 2.0
#: Fraction of samples at full scale.
CLIP_DEGRADED = 0.005
CLIP_UNUSABLE = 0.05
#: Speech-to-background ratio in dB (90th percentile speech frame vs the
#: 10th percentile frame). Genuine captures in this project sit at 18-45 dB.
SNR_UNUSABLE_DB = 6.0
SNR_DEGRADED_DB = 12.0
#: Overall level below which the clip is effectively silence.
SILENCE_DBFS = -55.0
#: A run of exact digital zeros inside the speech region longer than this is
#: not something a microphone produces (it always has a noise floor).
DROPOUT_MS = 30.0
#: Background level difference between the first and second half of the
#: non-speech frames that counts as an acoustic discontinuity.
FLOOR_JUMP_DB = 15.0


def _frame_db(audio: np.ndarray) -> np.ndarray:
    n = 1 + max(0, (len(audio) - _FRAME) // _HOP)
    idx = np.arange(_FRAME)[None, :] + _HOP * np.arange(n)[:, None]
    idx = np.minimum(idx, len(audio) - 1)
    rms = np.sqrt(np.mean(audio[idx] ** 2, axis=1)) + 1e-10
    return 20 * np.log10(rms)


def speech_mask(audio: np.ndarray) -> np.ndarray:
    """
    Energy VAD, per 10 ms frame. A frame is speech if it is 6 dB above the
    background estimate (15th percentile) and within 40 dB of the loudest
    frame; a 100 ms hangover keeps word endings and short pauses.

    Energy VAD is crude, but adequate for what it is used for here: deciding
    how much speech a clip has, and removing leading/trailing silence before
    embedding. It is not a word segmenter.
    """
    if len(audio) < _FRAME:
        return np.zeros(0, dtype=bool)
    db = _frame_db(audio)
    thr = max(np.percentile(db, 15) + 6.0, db.max() - 40.0)
    m = db > thr
    return np.convolve(m.astype(float), np.ones(21), "same") > 0


def trim_silence(audio: np.ndarray) -> np.ndarray:
    """
    Keep only the speech frames. Used before speaker embedding: silence and
    room noise carry the CHANNEL, not the speaker, and on browser captures
    they pull every speaker's embedding toward the same point. Measured on
    real captures this lowered the L1 EER from 9.2% to 7.7%.

    Falls back to the full clip if fewer than 1 s of speech survive, so a
    quiet speaker is never reduced to nothing.
    """
    m = speech_mask(audio)
    if not m.any():
        return audio
    keep = np.zeros(len(audio), dtype=bool)
    for i in np.flatnonzero(m):
        keep[i * _HOP:i * _HOP + _FRAME] = True
    out = audio[keep]
    return out if len(out) >= SAMPLE_RATE else audio


@dataclass
class IntegrityReport:
    """What the integrity layer measured, and what it concluded."""

    quality: str                      # "good" | "degraded" | "unusable"
    duration_s: float
    speech_s: float
    speech_ratio: float
    snr_db: float
    level_dbfs: float
    clipping_ratio: float
    source_rate: int | None = None
    source_codec: str = ""
    problems: list[str] = field(default_factory=list)    # quality reasons
    flags: list[str] = field(default_factory=list)       # integrity anomalies

    @property
    def usable(self) -> bool:
        return self.quality != "unusable"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["usable"] = self.usable
        return d


def _longest_zero_run_ms(audio: np.ndarray, region: np.ndarray) -> float:
    """Longest run of exact zeros strictly inside the speech region."""
    if not region.any():
        return 0.0
    first, last = np.flatnonzero(region)[[0, -1]]
    seg = audio[first * _HOP:last * _HOP + _FRAME]
    z = np.concatenate([[0], (seg == 0.0).astype(np.int8), [0]])
    d = np.diff(z)
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    if len(starts) == 0:
        return 0.0
    return float((ends - starts).max()) / SAMPLE_RATE * 1000


def analyse(audio: np.ndarray, *, source_rate: int | None = None,
            source_codec: str = "") -> IntegrityReport:
    """Measure the recording. Never raises."""
    audio = np.asarray(audio, dtype=np.float32)
    dur = len(audio) / SAMPLE_RATE
    problems, flags = [], []

    if len(audio) < _FRAME or not np.isfinite(audio).all():
        return IntegrityReport("unusable", dur, 0.0, 0.0, 0.0, -120.0, 0.0,
                               source_rate, source_codec,
                               problems=["no decodable audio"])

    db = _frame_db(audio)
    mask = speech_mask(audio)
    speech_s = float(mask.sum()) * _HOP / SAMPLE_RATE
    level = float(20 * np.log10(np.sqrt(np.mean(audio ** 2)) + 1e-10))
    snr = float(np.percentile(db, 90) - np.percentile(db, 10))
    clip = float(np.mean(np.abs(audio) >= 0.99))

    unusable = degraded = False
    if level < SILENCE_DBFS:
        problems.append(f"recording is essentially silent ({level:.0f} dBFS)")
        unusable = True
    if speech_s < MIN_SPEECH_S:
        problems.append(f"only {speech_s:.1f} s of speech (need at least {MIN_SPEECH_S:.0f} s)")
        unusable = True
    elif speech_s < GOOD_SPEECH_S:
        problems.append(f"short: {speech_s:.1f} s of speech")
        degraded = True
    if clip >= CLIP_UNUSABLE:
        problems.append(f"heavily clipped ({clip*100:.1f}% of samples at full scale)")
        unusable = True
    elif clip >= CLIP_DEGRADED:
        problems.append(f"some clipping ({clip*100:.1f}% of samples)")
        degraded = True
    if snr < SNR_UNUSABLE_DB:
        problems.append(f"speech barely above background ({snr:.0f} dB)")
        unusable = True
    elif snr < SNR_DEGRADED_DB:
        problems.append(f"noisy ({snr:.0f} dB speech-to-background)")
        degraded = True
    if source_rate is not None and source_rate < 8000:
        problems.append(f"sample rate {source_rate} Hz is below telephone band")
        unusable = True
    elif source_rate is not None and source_rate < 16000:
        problems.append(f"narrowband source ({source_rate} Hz)")
        degraded = True

    # -- integrity anomalies (flags, never verdicts) ------------------------
    # Both checks only mean something in a recording that otherwise HAS a
    # microphone noise floor. Studio and TTS output is routinely padded with
    # exact digital silence; flagging that would fire on every clean file
    # (measured: 13 of 200 genuine ASVspoof clips before this condition).
    bg_all = db[~mask]
    live_floor = bool(len(bg_all)) and bool((bg_all > -90.0).mean() > 0.9)
    zr = _longest_zero_run_ms(audio, mask)
    if live_floor and zr >= DROPOUT_MS:
        flags.append(f"{zr:.0f} ms of digital silence inside speech "
                     f"(microphones always have a noise floor; possible edit or dropout)")
    bg = bg_all[bg_all > -90.0] if live_floor else np.array([])
    if len(bg) >= 20:
        half = len(bg) // 2
        jump = abs(float(np.median(bg[:half]) - np.median(bg[half:])))
        if jump >= FLOOR_JUMP_DB:
            flags.append(f"background level changes by {jump:.0f} dB within the clip "
                         f"(possible splice of two recordings)")

    quality = "unusable" if unusable else "degraded" if degraded else "good"
    return IntegrityReport(quality, dur, speech_s, float(mask.mean()) if len(mask) else 0.0,
                           snr, level, clip, source_rate, source_codec, problems, flags)
