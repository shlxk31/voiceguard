"""
risk/fusion.py

Runtime for the TRAINED evidence-fusion model selected by
tools/fusion_experiment.py, stored in models/fusion_model.json.

The model maps per-model outputs (ECAPA cosine, AASIST log-odds, integrity
measurements) to a calibrated log-likelihood ratio for

    H1: bona fide speech of the claimed speaker
    H0: another speaker, or spoofed speech

Its two decision thresholds are not chosen here and not chosen by hand: the
experiment fixes them on dev out-of-fold scores (accept at FAR = 1%, reject
where the genuine false-rejection rate is 1%) and writes them into the same
file, along with where they came from.

Only logistic regression is supported at runtime: it was the model selected
(see results/fusion_experiment.json for why), it is fully specified by a few
numbers that can be read and checked, and it needs no pickle.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "fusion_model.json"
_EPS = 1e-6
_FEATURE_NAMES = {"cos": "ECAPA cosine", "lo_orig": "AASIST original log-odds",
                  "lo_adapt": "AASIST adapted log-odds", "speech_s": "speech seconds", "snr_db": "SNR"}


def features_from(cos: float | None, p_orig: float | None, p_adapt: float | None,
                  speech_s: float | None, snr_db: float | None) -> dict:
    """Raw model outputs -> the feature names the fusion model was trained on."""
    def lo(p):
        if p is None:
            return None
        p = min(max(float(p), _EPS), 1 - _EPS)
        return float(np.log((1 - p) / p))      # log-odds of bona fide
    return {"cos": cos, "lo_orig": lo(p_orig), "lo_adapt": lo(p_adapt),
            "speech_s": speech_s, "snr_db": snr_db}


@dataclass
class FusionThresholds:
    """Shaped like policy.ThresholdDerivation so the existing UI can draw it."""

    tau_allow: float          # LLR at or above which the fused evidence authenticates
    tau_deny: float           # LLR below which it rejects
    source: str
    amount: float = 0.0
    inputs: str = ""

    def explain(self) -> list[str]:
        return [
            "Fusion: logistic regression trained on ASVspoof 2019 LA dev (speakers",
            f"  disjoint from evaluation), inputs = {self.inputs}",
            f"Accept if fused LLR >= {self.tau_allow:+.2f}  (FAR = 1% on dev, out-of-fold)",
            f"Reject if fused LLR <  {self.tau_deny:+.2f}  (genuine FRR = 1% on dev, out-of-fold)",
            "In between: additional verification (random spoken digits)",
            f"Source: {self.source}",
        ]

    def to_dict(self) -> dict:
        return asdict(self)


class FusionModel:
    def __init__(self, path: Path | str = MODEL_PATH):
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Fusion model {Path(path).name} not found -- voice checks are disabled. "
                "Build it with tools/fusion_features.py then tools/fusion_experiment.py --export "
                "(see README, 'How to run').")
        d = json.loads(Path(path).read_text())
        if d["type"] != "logistic_regression":
            raise ValueError(f"unsupported fusion model type {d['type']!r}")
        self.features = list(d["features"])
        self.mean = np.asarray(d["scaler_mean"], float)
        self.scale = np.asarray(d["scaler_scale"], float)
        self.coef = np.asarray(d["coef"], float)
        self.intercept = float(d["intercept"])
        self.train_prior = float(d.get("train_prior", 0.5))
        self.thresholds = FusionThresholds(float(d["tau_accept_llr"]), float(d["tau_reject_llr"]),
                                           d.get("source", str(path)),
                                           inputs=", ".join(_FEATURE_NAMES.get(f, f) for f in self.features))
        self.meta = d

    def missing(self, feats: dict) -> list[str]:
        return [f for f in self.features if feats.get(f) is None]

    def llr(self, feats: dict) -> float:
        """Fused LLR. Raises if mandatory evidence is missing: there is no
        imputation, because guessing a model's output is fabricating it."""
        miss = self.missing(feats)
        if miss:
            raise ValueError(f"missing mandatory evidence: {', '.join(miss)}")
        x = (np.array([feats[f] for f in self.features], float) - self.mean) / self.scale
        logit = float(x @ self.coef + self.intercept)
        return logit - float(np.log(self.train_prior / (1 - self.train_prior)))

    def contributions(self, feats: dict) -> dict:
        """Per-feature share of the fused logit (coef * standardised value)."""
        x = (np.array([feats[f] for f in self.features], float) - self.mean) / self.scale
        return {f: float(c * v) for f, c, v in zip(self.features, self.coef, x)}
