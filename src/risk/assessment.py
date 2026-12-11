"""
risk/assessment.py

Turns one utterance's evidence into a verdict, in two strictly separate
stages:

  1. DETERMINISTIC SAFEGUARDS -- conditions under which no learned score may
     be trusted or acted on. Each exists for a stated reason, and none of
     them can be overridden by a high fusion score.
  2. LEARNED DECISION -- the trained fusion model's calibrated LLR compared
     with two thresholds fixed on validation data (risk/fusion.py).

Verdicts:
    AUTHENTICATED                     fused evidence >= accept threshold
    ADDITIONAL VERIFICATION REQUIRED  between the thresholds -> spoken digit challenge
    REJECTED                          fused evidence < reject threshold, or a
                                      failed safeguard that is not an attack signal
    SUSPICIOUS ACTIVITY               a safeguard that IS an attack signal (replay)
    INSUFFICIENT AUDIO QUALITY        the recording cannot support a decision

There is no transaction amount anywhere in this file. The earlier design
scaled the thresholds with a rupee "stake"; it was removed because the
thresholds must come from measured error rates, and a stake-dependent
threshold had no validation data behind it (at Rs.100 it authenticated half
of the impostors in tests/eval_live_system.py).

SAFEGUARDS, AND WHY EACH ONE EXISTS
  S1 replay        The exact recording was presented before. A live
                   utterance is never identical to an earlier one (closest
                   distinct pair in the archive: cosine 0.93; re-submissions:
                   1.000). Replay is absent from the fusion's training data
                   (ASVspoof LA has none), so the fusion cannot be trusted to
                   see it; this check does not need to.
  S2 audio quality The integrity layer says the clip is unusable (too little
                   speech, clipped, silent). Every model's output on such
                   audio is meaningless, and asking again costs the user a few
                   seconds; calling it an attack would be wrong.
  S3 model failure A mandatory input to the fusion is missing because a model
                   failed. Missing evidence is never treated as success: the
                   attempt fails closed.
  S4 challenge     The random digits were not spoken (challenge path only).
  S6 synthetic     The adapted AASIST alone gives 10:1 odds of synthetic speech
                   for THIS utterance (the gate enrolment already uses).
                   Measured: 0/104 held-out browser clips gated; 66% of
                   ASVspoof dev spoofs. Checked per utterance, so correct
                   challenge digits or a strong voice match cannot outweigh it.
                   On noisy audio (SNR < 12 dB) the same flag yields
                   INSUFFICIENT AUDIO QUALITY instead: there the model flags
                   genuine speech too, and nothing is authenticated either way.
  S5 manipulation  L4 (when available) judges the request to be prompt
                   injection or coercion. L4 is not in the learned fusion --
                   there is no labelled data for it -- so it may only withhold
                   authentication, never grant it.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..auth.service import GATE_LLR as SPOOF_GATE_LLR
from ..detector.integrity import SNR_DEGRADED_DB
from .engine import Decision, LayerEvidence, LAYER_INFO
from .fusion import FusionModel, features_from

AUTHENTICATED = "AUTHENTICATED"
REJECTED = "REJECTED"
SUSPICIOUS = "SUSPICIOUS ACTIVITY"
INSUFFICIENT = "INSUFFICIENT AUDIO QUALITY"
MORE_VERIFICATION = "ADDITIONAL VERIFICATION REQUIRED"

#: Three-way outcome for the existing UI styling and assistant phrasing.
OUTCOME = {AUTHENTICATED: "ALLOW", MORE_VERIFICATION: "CHALLENGE", INSUFFICIENT: "CHALLENGE",
           REJECTED: "DENY", SUSPICIOUS: "DENY"}

MAX_CHALLENGE_ROUNDS = 2
#: Fusion feature -> the model in auth/signal.analyse() that produces it.
MODEL_OF_FEATURE = {"cos": "L1_embed", "lo_adapt": "L3", "lo_orig": "L3_orig"}
#: L4 sub-score gate: the calibrated L4 LLR at which the request is treated
#: as manipulation. 10:1 odds; L4's calibration decides how often it is hit.
L4_GATE_LLR = -2.3


@dataclass
class Rule:
    rule: str
    fired: bool
    detail: str
    verdict: str = ""
    event: str = ""
    kind: str = "safeguard"          # safeguard | learned

    def to_dict(self) -> dict:
        return self.__dict__.copy()


FUSION_INFO = {
    "name": "Fusion", "model": "Logistic regression over ECAPA + AASIST (trained, ASVspoof LA dev)",
    "question": "All evidence combined: is this the enrolled user, speaking, for real?",
    "threat": "Impostor and synthetic speech, jointly", "score_label": "fused LLR",
}


class RiskAssessor:
    def __init__(self, fusion: FusionModel, calibrators: dict):
        """`calibrators` give each layer's own LLR for DISPLAY only; the
        decision uses the fusion model."""
        self.fusion = fusion
        self.cal = calibrators

    def _evidence(self, raw: dict, fused: float | None) -> list[LayerEvidence]:
        ev = []
        for lid, info in LAYER_INFO.items():
            s, cal = raw.get(lid), self.cal.get(lid)
            used = {"L1": "cos", "L3": "lo_adapt"}.get(lid) in self.fusion.features
            note = ("" if lid in ("L1", "L3") else
                    "reported, not used by the fusion (no labelled training data)" if lid == "L2" else
                    "can only withhold authentication (no labelled training data)")
            if s is None or cal is None:
                ev.append(LayerEvidence(lid, info["name"], info["model"], info["question"],
                                        info["threat"], info["score_label"], False,
                                        unavailable_reason="no score for this request"))
                continue
            llr = float(cal.llr(float(s)))
            reading = cal.odds_statement(float(s)) + (f" · {note}" if note else "")
            ev.append(LayerEvidence(lid, info["name"], info["model"], info["question"],
                                    info["threat"], info["score_label"], True, float(s), llr,
                                    1.0, llr if used else 0.0, reading))
        if fused is not None:
            ev.append(LayerEvidence("F", FUSION_INFO["name"], FUSION_INFO["model"],
                                    FUSION_INFO["question"], FUSION_INFO["threat"],
                                    FUSION_INFO["score_label"], True, fused, fused, 1.0, fused,
                                    f"decision input · accept >= {self.fusion.thresholds.tau_allow:+.2f}, "
                                    f"reject < {self.fusion.thresholds.tau_deny:+.2f}"))
        return ev

    def assess(self, raw: dict, *, l3_orig: float | None, integrity, replay: dict | None,
               model_errors: list | None = None, prior_llrs: list[float] | None = None,
               challenge_ok: bool | None = None, challenge_detail: str = "",
               rounds_done: int = 0) -> Decision:
        """
        raw        {"L1": cosine, "L2": P(playback), "L3": P(spoof, adapted), "L4": normality}
        l3_orig    P(spoof) from the original AASIST checkpoint
        prior_llrs fused LLRs of earlier utterances in this request (challenge path)
        """
        t = self.fusion.thresholds
        rules: list[Rule] = []
        verdict = None

        def fire(rule, cond, detail, v, event=""):
            rules.append(Rule(rule, bool(cond), detail, v if cond else "", event if cond else ""))
            return bool(cond)

        # ------------------------------------------------- safeguards --
        if fire("S1 replay", replay is not None,
                (f"this exact recording was already presented ({replay['match']}, cosine "
                 f"{replay['similarity']:.3f}, first seen {replay['ts'][:19]})") if replay
                else "no previous presentation of this recording", SUSPICIOUS, "replay_detected"):
            verdict = SUSPICIOUS
        elif fire("S2 audio quality", integrity is not None and not integrity.usable,
                  "; ".join(integrity.problems) if integrity is not None and not integrity.usable
                  else "recording is usable", INSUFFICIENT):
            verdict = INSUFFICIENT

        feats = features_from(raw.get("L1"), l3_orig, raw.get("L3"),
                              integrity.speech_s if integrity is not None else None,
                              integrity.snr_db if integrity is not None else None)
        fused = None
        # Only failures of models the fusion consumes block the decision; a
        # display-only model (L2, a non-fused AASIST) failing is reported, not fatal.
        mandatory = {MODEL_OF_FEATURE[f] for f in self.fusion.features if f in MODEL_OF_FEATURE}
        model_errors = [e for e in (model_errors or []) if e.split(":")[0] in mandatory]
        if verdict is None:
            miss = self.fusion.missing(feats)
            if fire("S3 model failure", bool(miss) or bool(model_errors),
                    (f"mandatory evidence unavailable ({', '.join(miss) or 'model error'}"
                     + (f"; {'; '.join(model_errors)}" if model_errors else "") + "); failing closed")
                    if (miss or model_errors) else "all mandatory models produced output",
                    REJECTED, "model_failure"):
                verdict = REJECTED
            else:
                fused = self.fusion.llr(feats)
        l3_llr = (float(self.cal["L3"].llr(raw["L3"]))
                  if raw.get("L3") is not None and "L3" in self.cal else None)
        synthetic = l3_llr is not None and l3_llr <= SPOOF_GATE_LLR
        # On noisy audio the adapted AASIST calls genuine speech synthetic
        # (tests/eval_live_system.py: 25/28 genuine clips at 0 dB SNR), so there
        # the verdict is "re-record". Nothing is authenticated either way.
        noisy = integrity is not None and integrity.snr_db < SNR_DEGRADED_DB
        if verdict is None and fire(
                "S6 synthetic speech", synthetic,
                "adapted AASIST unavailable" if l3_llr is None else
                f"adapted AASIST calibrated LLR {l3_llr:+.2f} {'<=' if synthetic else '>'} gate "
                f"{SPOOF_GATE_LLR:+.1f} (10:1 odds synthetic, checked per utterance)"
                + (f"; audio too noisy ({integrity.snr_db:.0f} dB) to trust this, re-record"
                   if synthetic and noisy else ""),
                INSUFFICIENT if noisy else SUSPICIOUS,
                "synthetic_suspected_noisy" if noisy else "synthetic_suspected"):
            verdict = INSUFFICIENT if noisy else SUSPICIOUS
        if verdict is None and fire("S4 challenge prompt", challenge_ok is False,
                                    challenge_detail or "no challenge prompt required",
                                    REJECTED, "challenge_failed"):
            verdict = REJECTED

        l4 = raw.get("L4")
        l4_llr = float(self.cal["L4"].llr(l4)) if l4 is not None and "L4" in self.cal else None
        manip = l4_llr is not None and l4_llr <= L4_GATE_LLR
        rules.append(Rule("S5 manipulation", manip,
                          f"L4 judges the request manipulative (LLR {l4_llr:+.2f})" if manip
                          else ("L4 unavailable" if l4_llr is None else f"L4 LLR {l4_llr:+.2f}"),
                          "", "manipulation_suspected" if manip else ""))

        # -------------------------------------------- learned decision --
        combined = fused
        if verdict is None:
            history = list(prior_llrs or [])
            combined = sum(history + [fused]) / (len(history) + 1)
            over = " (mean over utterances in this request)" if history else ""
            if fire("F reject", combined < t.tau_deny,
                    f"fused evidence {combined:+.2f} < reject threshold {t.tau_deny:+.2f}{over}",
                    REJECTED, "fusion_rejected"):
                verdict = REJECTED
            elif fused < t.tau_deny and history:
                fire("F reject (challenge utterance)", True,
                     f"the challenge utterance alone is below the reject threshold ({fused:+.2f})",
                     REJECTED, "fusion_rejected")
                verdict = REJECTED
            elif combined >= t.tau_allow and not manip and not (integrity and integrity.flags):
                fire("F accept", True, f"fused evidence {combined:+.2f} >= accept threshold "
                     f"{t.tau_allow:+.2f}{over}", AUTHENTICATED)
                verdict = AUTHENTICATED
            else:
                why = (f"request flagged as manipulative by L4" if manip and combined >= t.tau_allow else
                       f"integrity anomaly: {integrity.flags[0]}" if integrity and integrity.flags
                       and combined >= t.tau_allow else
                       f"fused evidence {combined:+.2f} is between the reject ({t.tau_deny:+.2f}) "
                       f"and accept ({t.tau_allow:+.2f}) thresholds{over}")
                if rounds_done >= MAX_CHALLENGE_ROUNDS:
                    why += f"; {MAX_CHALLENGE_ROUNDS} challenge rounds used, a non-voice factor is needed"
                fire("F uncertain", True, why, MORE_VERIFICATION)
                verdict = MORE_VERIFICATION
        for r in rules:
            if r.rule.startswith("F "):
                r.kind = "learned"

        d = Decision(outcome=OUTCOME[verdict], amount=0.0,
                     fused_llr=float(combined) if combined is not None else 0.0,
                     thresholds=t, evidence=self._evidence(raw, fused), fusion_rule="trained-LR")
        d.verdict = verdict
        d.rules = [r.to_dict() for r in rules]
        d.reasons = [r.to_dict() for r in rules if r.fired and r.verdict]
        d.integrity = integrity.to_dict() if integrity is not None else None
        d.replay = replay
        d.this_utterance_llr = fused
        d.features = feats
        return d

    @staticmethod
    def can_challenge(d: Decision, rounds_done: int) -> bool:
        return d.verdict == MORE_VERIFICATION and rounds_done < MAX_CHALLENGE_ROUNDS
