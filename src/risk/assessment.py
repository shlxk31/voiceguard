"""
risk/assessment.py

The central risk assessment: turns every layer's output into ONE of five
verdicts, by an ordered list of explicit rules.

    AUTHENTICATED                     evidence clears the bar for this stake
    ADDITIONAL VERIFICATION REQUIRED  evidence favours the user but not by enough
    INSUFFICIENT AUDIO QUALITY        the recording cannot support a decision
    REJECTED                          the voice is not the enrolled user's
    SUSPICIOUS ACTIVITY               specific evidence of an attack

WHY RULES ON TOP OF THE FUSED SCORE, AND NOT JUST THE FUSED SCORE
risk/engine.py already fuses calibrated LLRs by the weakest-link rule and
compares the result with a cost-derived threshold. That is kept unchanged as
rule R7-R9 below. What it cannot do on its own is say WHY, and three
distinctions matter operationally:

 1. Bad audio is not an attack. A half-second or clipped recording drives L1
    and L3 to extreme values; a fused score cannot tell that apart from a
    deepfake. The integrity layer can, so it is consulted first.
 2. Attack evidence must not depend on the stake. Under the cost policy
    alone, a synthetic voice asking to "turn off the lights" (low stake, low
    bar) could be challenged or even allowed. A replayed or synthetic
    recording is an attack whatever it asks for, so those layers act as
    GATES that fire independently of the threshold.
 3. "Not convinced" and "convinced it is an attack" are different answers.
    The original policy denied whenever the fused LLR fell below tau_deny,
    which for a high stake is a POSITIVE number: a genuine user whose evidence
    favoured them (LLR +0.5) was denied outright at Rs.75,000 and never offered
    the challenge. Denying is only justified when the evidence actually
    favours an attack (LLR < 0). Above zero, a challenge -- which produces NEW
    evidence, and a random prompt no recording can contain -- is strictly
    better for the genuine user and no better for an attacker.

WHERE EACH NUMBER COMES FROM
  * GATE_LLR = -2.3 (10:1 in favour of attack). Calibration, not this file,
    decides how often a layer can reach it: a layer whose raw score is
    unreliable on live audio (L2) gets flat calibrated LLRs and rarely can.
    tools/fit_live_calibrators.py reports each gate's measured false-alarm
    rate on held-out genuine audio.
  * tau_allow / tau_deny: risk/policy.py (Bayes-risk derivation, cited there).
  * MAX_CHALLENGE_ROUNDS = 2: two fresh utterances is the most a voice-only
    flow should ask for; beyond that the honest answer is another factor.

A high speaker similarity can never override an attack gate: the gates are
evaluated before the policy, and the policy uses the minimum over layers.
"""

from __future__ import annotations

from dataclasses import dataclass

from .engine import Decision, DecisionEngine
from .policy import RiskPolicy

AUTHENTICATED = "AUTHENTICATED"
REJECTED = "REJECTED"
SUSPICIOUS = "SUSPICIOUS ACTIVITY"
INSUFFICIENT = "INSUFFICIENT AUDIO QUALITY"
MORE_VERIFICATION = "ADDITIONAL VERIFICATION REQUIRED"

#: The three-way outcome each verdict corresponds to, kept so the existing UI
#: styling, the assistant's phrasing and the L4 history all keep working.
OUTCOME = {AUTHENTICATED: RiskPolicy.ALLOW, MORE_VERIFICATION: RiskPolicy.CHALLENGE,
           INSUFFICIENT: RiskPolicy.CHALLENGE, REJECTED: RiskPolicy.DENY,
           SUSPICIOUS: RiskPolicy.DENY}

GATE_LLR = -2.3
MAX_CHALLENGE_ROUNDS = 2

_GATE_TEXT = {
    "L3": ("synthetic_suspected", "the voice shows the artefacts of AI-generated speech"),
    "L2": ("playback_suspected", "the audio shows loudspeaker-playback characteristics"),
    "L4": ("manipulation_suspected", "the request reads as manipulation or prompt injection"),
}


@dataclass
class RuleResult:
    rule: str
    fired: bool
    detail: str
    verdict: str = ""
    event: str = ""          # security event type to log, if any

    def to_dict(self) -> dict:
        return {"rule": self.rule, "fired": self.fired, "detail": self.detail,
                "verdict": self.verdict, "event": self.event}


class RiskAssessor:
    def __init__(self, engine: DecisionEngine, gate_llr: float = GATE_LLR):
        self.engine = engine
        self.gate_llr = gate_llr

    def assess(self, raw_scores: dict, stake: float, *, integrity=None,
               replay: dict | None = None, prior_llr: float | None = None,
               challenge_ok: bool | None = None, challenge_detail: str = "",
               rounds_done: int = 0) -> Decision:
        """
        raw_scores   per-layer native scores (None = layer unavailable)
        stake        Rs. at stake, from risk/stake.py -- never chosen by the user
        integrity    detector.integrity.IntegrityReport
        replay       a match from ProfileStore.find_replay, or None
        prior_llr    evidence carried from earlier utterances (challenge path)
        challenge_ok whether the challenge prompt was spoken correctly
        rounds_done  challenge rounds already completed for this request
        """
        d = self.engine.decide(raw_scores, stake)
        own = d.fused_llr
        total = own + (prior_llr or 0.0) if prior_llr is not None else own
        t = self.engine.policy.thresholds(stake)
        d.fused_llr, d.thresholds = total, t
        llr = {e.layer_id: e.llr for e in d.evidence if e.available}
        rules: list[RuleResult] = []

        def gate(rule, cond, detail, verdict, event=""):
            r = RuleResult(rule, bool(cond), detail, verdict if cond else "", event if cond else "")
            rules.append(r)
            return r.fired

        verdict = None
        # R1 -- the exact recording has been presented before.
        if gate("R1 replay", replay is not None,
                (f"this exact recording was already presented ({replay['match']}, "
                 f"cosine {replay['similarity']:.3f}, first seen {replay['ts'][:19]})")
                if replay else "no previous presentation of this recording",
                SUSPICIOUS, "replay_detected"):
            verdict = SUSPICIOUS
        # R0 -- nothing measured on unusable audio is trustworthy.
        elif gate("R0 audio quality", integrity is not None and not integrity.usable,
                  "; ".join(integrity.problems) if integrity is not None and not integrity.usable
                  else "recording is usable", INSUFFICIENT):
            verdict = INSUFFICIENT
        # R2 -- the random challenge prompt was not spoken.
        elif gate("R2 challenge prompt", challenge_ok is False,
                  challenge_detail or "challenge prompt not required", REJECTED,
                  "challenge_failed"):
            verdict = REJECTED
        else:
            # R3-R5 -- attack-specific gates, independent of the stake.
            for lid in ("L3", "L2", "L4"):
                ev, text = _GATE_TEXT[lid]
                v = llr.get(lid)
                if gate(f"R{3 + ('L3', 'L2', 'L4').index(lid)} {lid} gate",
                        v is not None and v <= self.gate_llr,
                        (f"{text} (LLR {v:+.2f} <= {self.gate_llr})" if v is not None and v <= self.gate_llr
                         else f"{lid} {'LLR %+.2f' % v if v is not None else 'unavailable'}"),
                        SUSPICIOUS, ev):
                    verdict = SUSPICIOUS
                    break
        if verdict is None:
            v1 = llr.get("L1")
            # R6 -- identity mismatch: the voice is not the enrolled user's.
            if gate("R6 identity", v1 is not None and v1 <= self.gate_llr,
                    (f"the voice does not match the enrolled voiceprint (L1 LLR {v1:+.2f})"
                     if v1 is not None and v1 <= self.gate_llr else
                     f"L1 LLR {v1:+.2f}" if v1 is not None else "no voiceprint evidence"),
                    REJECTED, "identity_mismatch"):
                verdict = REJECTED
        if verdict is None:
            weakest = min((e for e in d.evidence if e.available),
                          key=lambda e: e.contribution, default=None)
            wid = weakest.layer_id if weakest else ""
            flags = list(integrity.flags) if integrity is not None else []
            degraded = integrity is not None and integrity.quality == "degraded"
            # R7 -- enough evidence for this stake.
            if gate("R7 policy allow", total >= t.tau_allow and not flags,
                    f"evidence {total:+.2f} >= {t.tau_allow:.2f} required for a "
                    f"Rs.{stake:,.0f} stake" + (" (combined over utterances)" if prior_llr is not None else ""),
                    AUTHENTICATED):
                verdict = AUTHENTICATED
            # R8 -- evidence actually favours an attack, and is below tau_deny.
            elif gate("R8 policy deny", total < t.tau_deny and total < 0,
                      f"evidence {total:+.2f} favours an attack and is below {t.tau_deny:.2f}; "
                      f"weakest layer {wid}",
                      REJECTED if wid == "L1" else SUSPICIOUS,
                      "identity_mismatch" if wid == "L1" else "weak_attack_evidence"):
                verdict = REJECTED if wid == "L1" else SUSPICIOUS
            # R9 -- uncertain identity on poor audio: ask for a better recording.
            elif gate("R9 re-record", degraded and wid == "L1" and prior_llr is None,
                      "voice match is inconclusive and the recording is degraded ("
                      + "; ".join(integrity.problems if integrity is not None else []) + ")",
                      INSUFFICIENT):
                verdict = INSUFFICIENT
            # R10 -- otherwise ask for more evidence, while rounds remain.
            else:
                why = (f"integrity anomaly: {flags[0]}" if flags and total >= t.tau_allow else
                       f"evidence {total:+.2f} is below the {t.tau_allow:.2f} needed for a "
                       f"Rs.{stake:,.0f} stake")
                if rounds_done >= MAX_CHALLENGE_ROUNDS:
                    why += f"; {MAX_CHALLENGE_ROUNDS} challenge rounds used, a non-voice factor is needed"
                gate("R10 more evidence", True, why, MORE_VERIFICATION)
                verdict = MORE_VERIFICATION

        d.verdict = verdict
        d.outcome = OUTCOME[verdict]
        d.rules = [r.to_dict() for r in rules]
        d.reasons = [r.to_dict() for r in rules if r.fired]
        d.integrity = integrity.to_dict() if integrity is not None else None
        d.replay = replay
        return d

    @staticmethod
    def can_challenge(d: Decision, rounds_done: int) -> bool:
        """A challenge is offered only for the 'more evidence' verdict."""
        return d.verdict == MORE_VERIFICATION and rounds_done < MAX_CHALLENGE_ROUNDS
