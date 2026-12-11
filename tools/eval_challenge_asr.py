"""
tools/eval_challenge_asr.py

Measures how reliably the spoken digit challenge is recognised, and how often
a WRONG answer is wrongly accepted, for several ASR configurations.

    .venv/bin/python tools/eval_challenge_asr.py

Writes results/challenge_asr.json.

TEST SET, AND WHAT IT CAN AND CANNOT SHOW
Spoken digit strings are synthesised with the macOS `say` voices (Indian,
British, American, Australian and South African English), clean and with white noise at
15 dB SNR. These are real ASR inputs with real accent variation, but they are
TTS, not live human speech: the numbers below measure the transcription
step, not a field success rate. Human-speech validation requires recordings
of people answering live challenges, which this repository does not have.

Two rates matter:
  * pass rate     -- correct digits spoken, challenge accepted
  * false accept  -- a DIFFERENT random digit string spoken (as a replayed old
                     answer would be), challenge accepted anyway
Transcription never establishes identity on its own: in the app, a matched
challenge only allows the voice evidence of the same utterance to count.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.assistant.challenge import ChallengeBook, digits_in, N_DIGITS  # noqa: E402
from src.auth import signal  # noqa: E402

VOICES = ["Aman", "Rishi", "Daniel", "Karen", "Samantha", "Tessa"]
N_STRINGS = 12
WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
#: The initial prompt primes the decoder towards a digit sequence, the
#: standard way to bias Whisper's vocabulary without fine-tuning.
PROMPT = "The speaker reads out digits: three, one, four, one, five."
CONFIGS = {
    "base_default": dict(model="base", beam_size=1, initial_prompt=None),
    "base_beam5_prompt": dict(model="base", beam_size=5, initial_prompt=PROMPT),
    "small_beam5_prompt": dict(model="small", beam_size=5, initial_prompt=PROMPT),
}


def tts(text: str, voice: str, out: Path) -> np.ndarray:
    subprocess.run(["say", "-v", voice, "-r", "160", "-o", str(out), text], check=True, timeout=60)
    return signal.decode(out.read_bytes()).audio


def main():
    import argparse
    from faster_whisper import WhisperModel
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=",".join(CONFIGS), help="comma-separated subset of CONFIGS")
    names = ap.parse_args().configs.split(",")
    rng = np.random.default_rng(5)
    tmp = Path(tempfile.mkdtemp())
    strings = ["".join(str(d) for d in rng.integers(0, 10, N_DIGITS)) for _ in range(N_STRINGS)]
    clips = []
    for v in VOICES:
        for s in strings:
            a = tts(", ".join(WORDS[int(d)] for d in s), v, tmp / f"{v}_{s}.aiff")
            for cond in ("clean", "noise15"):
                x = a if cond == "clean" else (a + rng.normal(0, np.sqrt(np.mean(a**2) / 10**1.5), len(a))).astype(np.float32)
                wrong = "".join(str(d) for d in rng.integers(0, 10, N_DIGITS))
                clips.append({"voice": v, "cond": cond, "said": s, "audio": x, "wrong_expected": wrong})
    print(f"{len(clips)} clips", flush=True)

    res = {}
    models = {}
    for name, cfg in ((n, CONFIGS[n]) for n in names):
        if cfg["model"] not in models:
            models[cfg["model"]] = WhisperModel(cfg["model"], device="cpu", compute_type="int8")
        m = models[cfg["model"]]
        rows = []
        for c in clips:
            segs, _ = m.transcribe(c["audio"], beam_size=cfg["beam_size"], language="en",
                                   initial_prompt=cfg["initial_prompt"], vad_filter=False)
            heard = " ".join(s.text for s in segs).strip()
            rows.append({"voice": c["voice"], "cond": c["cond"], "said": c["said"], "heard": heard,
                         "wrong_expected": c["wrong_expected"], "digits": digits_in(heard),
                         "pass": ChallengeBook.check(c["said"], heard).matched,
                         "exact": digits_in(heard) == c["said"],
                         "false_accept": ChallengeBook.check(c["wrong_expected"], heard).matched})
        summ = {}
        for cond in ("clean", "noise15"):
            r = [x for x in rows if x["cond"] == cond]
            summ[cond] = {"n": len(r), "pass_rate": float(np.mean([x["pass"] for x in r])),
                          "exact_rate": float(np.mean([x["exact"] for x in r])),
                          "false_accept_rate": float(np.mean([x["false_accept"] for x in r]))}
        summ["per_voice_pass"] = {v: float(np.mean([x["pass"] for x in rows if x["voice"] == v])) for v in VOICES}
        summ["failures"] = [{k: x[k] for k in ("voice", "cond", "said", "heard")} for x in rows if not x["pass"]]
        summ["false_accepts"] = [{k: x[k] for k in ("voice", "cond", "said", "heard", "digits", "wrong_expected")}
                                 for x in rows if x["false_accept"]]
        summ["rows"] = [{k: x[k] for k in ("voice", "cond", "said", "heard", "wrong_expected")} for x in rows]
        res[name] = summ
        print(name, {k: summ[k] for k in ("clean", "noise15")}, flush=True)
    (ROOT / "results" / "challenge_asr.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
