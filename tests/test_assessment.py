"""
tests/test_assessment.py

Unit tests of the decision LOGIC in src/risk/assessment.py: that each
safeguard fires when it should, cannot be overridden by a strong fused
score, and that the learned stage maps scores to verdicts at its thresholds.

These tests use a hand-written fusion file with known coefficients so the
expected verdict of every case can be stated exactly. They test logic, not
performance; no performance number anywhere is derived from them.

    .venv/bin/python -m pytest tests/test_assessment.py -q
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.detector.integrity import IntegrityReport  # noqa: E402
from src.risk import assessment as A  # noqa: E402
from src.risk.calibration import load_calibrators  # noqa: E402
from src.risk.fusion import FusionModel  # noqa: E402


@pytest.fixture(scope="module")
def assessor(tmp_path_factory):
    # fused LLR = 10 * (cos - 0.5): accept at cos >= 0.6, reject below cos 0.4
    p = tmp_path_factory.mktemp("f") / "fusion.json"
    p.write_text(json.dumps({
        "type": "logistic_regression", "features": ["cos"], "scaler_mean": [0.5],
        "scaler_scale": [0.1], "coef": [1.0], "intercept": 0.0, "train_prior": 0.5,
        "tau_accept_llr": 1.0, "tau_reject_llr": -1.0, "ecapa_only_cos_threshold": 0.6}))
    return A.RiskAssessor(FusionModel(p), load_calibrators(ROOT / "models" / "calibrators_live.json"))


def ig(quality="good", flags=()):
    return IntegrityReport(quality, 6.0, 4.0, 0.7, 20.0, -30.0, 0.0,
                           problems=[] if quality != "unusable" else ["too short"], flags=list(flags))


def run(a, cos, raw_l3=0.01, **kw):
    kw.setdefault("integrity", ig())
    kw.setdefault("replay", None)
    return a.assess({"L1": cos, "L2": None, "L3": raw_l3, "L4": None}, l3_orig=0.01, **kw)


def test_accept_band_reject(assessor):
    assert run(assessor, 0.65).verdict == A.AUTHENTICATED
    assert run(assessor, 0.50).verdict == A.MORE_VERIFICATION
    assert run(assessor, 0.35).verdict == A.REJECTED


def test_replay_overrides_a_perfect_match(assessor):
    d = run(assessor, 0.99, replay={"match": "identical audio", "similarity": 1.0, "ts": "2026-01-01T00:00:00"})
    assert d.verdict == A.SUSPICIOUS and d.reasons[0]["rule"] == "S1 replay"


def test_unusable_audio_is_not_an_attack(assessor):
    d = run(assessor, 0.10, integrity=ig("unusable"))
    assert d.verdict == A.INSUFFICIENT


def test_missing_evidence_fails_closed(assessor):
    d = run(assessor, None)
    assert d.verdict == A.REJECTED and d.reasons[0]["rule"] == "S3 model failure"
    d = run(assessor, 0.99, model_errors=["L1_embed: RuntimeError"])
    assert d.verdict == A.REJECTED and d.reasons[0]["rule"] == "S3 model failure"


def test_display_only_model_failure_does_not_block(assessor):
    # the test fusion uses cos only; the original AASIST is not a fusion input
    d = run(assessor, 0.65, model_errors=["L3_orig: RuntimeError: boom"])
    assert d.verdict == A.AUTHENTICATED


def test_synthetic_gate_cannot_be_overridden_by_voice_or_digits(assessor):
    d = run(assessor, 0.99, prior_llrs=[5.0], challenge_ok=True,
            raw_l3=0.9999)
    assert d.verdict == A.SUSPICIOUS and d.reasons[0]["rule"] == "S6 synthetic speech"


def test_wrong_challenge_digits_reject_even_with_perfect_voice(assessor):
    d = run(assessor, 0.99, prior_llrs=[0.5], challenge_ok=False, challenge_detail="wrong digits")
    assert d.verdict == A.REJECTED and d.reasons[0]["rule"] == "S4 challenge prompt"


def test_challenge_averages_and_needs_each_utterance_above_reject(assessor):
    # prior 0.5, this utterance cos 0.65 -> 1.5; mean 1.0 >= accept
    assert run(assessor, 0.65, prior_llrs=[0.5], challenge_ok=True).verdict == A.AUTHENTICATED
    # strong prior cannot rescue a challenge utterance below the reject threshold
    d = run(assessor, 0.38, prior_llrs=[5.0], challenge_ok=True)
    assert d.verdict == A.REJECTED


def test_integrity_flag_withholds_authentication(assessor):
    d = run(assessor, 0.9, integrity=ig(flags=["100 ms of digital silence inside speech"]))
    assert d.verdict == A.MORE_VERIFICATION


def test_rounds_exhausted_still_never_authenticates_in_band(assessor):
    d = run(assessor, 0.5, prior_llrs=[0.0, 0.0], challenge_ok=True, rounds_done=2)
    assert d.verdict == A.MORE_VERIFICATION and not A.RiskAssessor.can_challenge(d, 2)


def test_digit_check_requires_every_digit_in_order():
    from src.assistant.challenge import ChallengeBook
    ok = lambda e, t: ChallengeBook.check(e, t).matched  # noqa: E731
    assert ok("74291", "seven four two nine one")
    assert ok("74291", "742-91.")
    assert ok("88830", "E, E, E, E, 3, 0")                  # one stray repeated digit
    assert ok("74291", "open the door for me, seven four two nine one")   # passphrase digits ignored
    assert not ok("18136", "7 8 1 3 6")                     # one wrong digit
    assert not ok("95923", "9-2-3")                         # missing digits
    assert not ok("74291", "seven four two two two nine one")  # too many stray digits
    assert not ok("74291", "hey alexa turn off the lights")


def test_synthetic_flag_on_noisy_audio_asks_to_re_record(assessor):
    noisy = IntegrityReport("degraded", 6.0, 4.0, 0.7, 8.0, -30.0, 0.0,
                            problems=["noisy (8 dB speech-to-background)"], flags=[])
    d = run(assessor, 0.99, raw_l3=0.9999, integrity=noisy)
    assert d.verdict == A.INSUFFICIENT and d.reasons[0]["rule"] == "S6 synthetic speech"
