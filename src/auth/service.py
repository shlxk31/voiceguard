"""
auth/service.py

Enrolment and verification logic shared by both web apps.

ENROLMENT IS A PIPELINE, NOT AN UPLOAD
A voiceprint is only as good as the clips it was built from, and every error
made at enrolment is paid for at every later verification: a template that
averages in a silent clip, a clip of someone else, or the same clip twice is
biased towards the channel and away from the speaker. Each submitted clip
therefore passes, in order:

  1. decode           -- unreadable data is rejected, not guessed at
  2. integrity (L0)   -- enough speech, not clipped, not buried in noise
  3. replay check     -- not a recording already presented to the system,
                         and not a duplicate of another clip in this batch
                         (the `demo` user in data/captures enrolled the same
                         clip twice: nothing stopped it)
  4. synthetic check  -- L3 gate: a deepfake must not become a voiceprint
  5. consistency      -- every accepted clip must sound like the same speaker
                         as the others (leave-one-out cosine, judged by the
                         calibrated L1 LLR). The worst outlier is removed,
                         one at a time, until the rest agree.

Then at least MIN_CLIPS clips and MIN_SPEECH_S seconds of speech must
survive. Only then is a template written -- atomically with its sample rows.

RE-ENROLMENT, AND WHY A TEMPLATE CANNOT SIMPLY BE OVERWRITTEN
Before this change, anyone who typed a user id could press Reset and enrol
their own voice: account takeover in two clicks. Now:

  * new clips that MATCH the existing voiceprint (L1 LLR > 0) are added to
    it -- the template grows to cover new microphones, rooms and speaking
    styles, which is the main defence against the system becoming too
    strict as the user's conditions drift;
  * new clips that do NOT match are refused, unless this user produced an
    AUTHENTICATED verification within the last REVERIFY_WINDOW_MIN minutes,
    in which case the template is replaced by a new version;
  * Reset itself requires the same recent verification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from . import signal
from ..context.profile import ProfileStore, UserProfile
from ..risk.calibration import ScoreCalibrator

MIN_CLIPS = 3
#: Measured on held-out browser clips of one speaker (genuine side only):
#: median genuine cosine 0.51 / 0.63 / 0.67 / 0.69 with templates of
#: 1 / 3 / 5 / 8 clips (~2-3.5 s of speech each). 4 s of speech gave a template
#: near the 1-2 clip end of that curve.
MIN_SPEECH_S = 10.0
#: Cosine at or above which two embeddings are the same recording. Measured:
#: re-submitted clips score 1.000; the closest two DISTINCT recordings in
#: data/captures reach 0.93.
REPLAY_COSINE = 0.985
REVERIFY_WINDOW_MIN = 10
#: Enrolment safeguards, on each model's own calibrated LLR (10:1 odds).
#: There is no claimed speaker yet, so the fusion model cannot be used here.
#: Measured cost (results/live_calibration.json): the L3 gate fires on 3.8%
#: of held-out genuine browser clips, i.e. occasionally one clip must be
#: re-recorded; the L1 consistency gate fired on none.
GATE_LLR = -2.3


@dataclass
class ClipVerdict:
    index: int
    accepted: bool
    reason: str = ""
    quality: str = ""
    speech_s: float = 0.0
    snr_db: float = 0.0
    duration_s: float = 0.0
    consistency: float | None = None
    l3: float | None = None
    _embedding: np.ndarray | None = field(default=None, repr=False)
    _sha: str = field(default="", repr=False)

    def public(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    def row(self) -> dict:
        return {"accepted": self.accepted, "reason": self.reason, "embedding": self._embedding,
                "audio_sha256": self._sha, "duration_s": self.duration_s,
                "speech_s": self.speech_s, "snr_db": self.snr_db, "quality": self.quality,
                "consistency": self.consistency}


class VoiceAuthService:
    def __init__(self, store: ProfileStore, calibrators: dict[str, ScoreCalibrator]):
        self.store = store
        self.cal = calibrators

    # ------------------------------------------------------------ scoring --
    def analyse(self, data: bytes) -> signal.SignalAnalysis:
        return signal.analyse(signal.decode(data))

    def replay(self, a: signal.SignalAnalysis) -> dict | None:
        """Only usable audio is fingerprinted: two muted-microphone clips are
        identical PCM, and calling that a replay would be a false alarm."""
        if not a.integrity.usable or a.embedding is None:
            return None
        return self.store.find_replay(a.decoded.sha256, a.embedding, REPLAY_COSINE)

    @staticmethod
    def similarity(user: UserProfile, a: signal.SignalAnalysis) -> float | None:
        if a.embedding is None or user.embedding is None:
            return None
        return float(np.dot(user.embedding, a.embedding))

    def recently_verified(self, user_id: str) -> bool:
        ts = self.store.last_authenticated(user_id)
        return bool(ts) and datetime.utcnow() - datetime.fromisoformat(ts) \
            <= timedelta(minutes=REVERIFY_WINDOW_MIN)

    # ---------------------------------------------------------- enrolment --
    def enroll(self, user: UserProfile, blobs: list[bytes]) -> dict:
        # Changing an existing voiceprint -- adding clips or replacing it -- is a
        # credential change and needs a recent AUTHENTICATED voice check. Matching
        # the template instead was not enough: four clips of OTHER speakers
        # averaged to a cosine of 0.49 with a user's template (L1 LLR +0.001)
        # and were added to it (tests/eval_live_system.py).
        if user.embedding is not None and not self.recently_verified(user.user_id):
            self.store.log_event("template_change_blocked", "warning", user_id=user.user_id,
                                 detail={"clips_offered": len(blobs)})
            return {"user_id": user.user_id, "clips": [], "n_samples": 0, "speech_s": 0.0,
                    "enrolled": False, "mode": "blocked", "error": (
                        "This account already has a voiceprint. To add to it or replace it, "
                        "first make a voice request that is AUTHENTICATED, then enrol again "
                        f"within {REVERIFY_WINDOW_MIN} minutes.")}
        clips: list[ClipVerdict] = []
        for i, data in enumerate(blobs):
            c = ClipVerdict(i, False)
            clips.append(c)
            try:
                a = self.analyse(data)
            except signal.AudioDecodeError as exc:
                c.reason = str(exc)
                continue
            ig = a.integrity
            c.quality, c.speech_s, c.snr_db, c.duration_s = ig.quality, ig.speech_s, ig.snr_db, ig.duration_s
            c._sha, c._embedding, c.l3 = a.decoded.sha256, a.embedding, a.l3
            if not ig.usable:
                c.reason = "unusable audio: " + "; ".join(ig.problems)
                continue
            failed = [e for e in a.model_errors if e.split(":")[0] in ("L1_embed", "L3")]
            if failed:
                c.reason = f"a required model failed, so this clip cannot be checked ({'; '.join(failed)})"
                continue
            dup = next((o for o in clips[:-1] if o.accepted and (
                o._sha == c._sha or float(o._embedding @ c._embedding) >= REPLAY_COSINE)), None)
            if dup is not None:
                c.reason = f"duplicate of clip {dup.index + 1} in this enrolment"
                continue
            hit = self.replay(a)
            if hit is not None and hit["src"] == "enrolment" and hit["user_id"] == user.user_id:
                c.reason = "this clip is already part of your voiceprint"
                continue
            if hit is not None:
                c.reason = f"this recording was already presented to the system ({hit['match']})"
                self.store.log_event("replay_at_enrolment", "critical", user_id=user.user_id,
                                     detail=hit)
                continue
            if "L3" in self.cal and self.cal["L3"].llr(c.l3) <= GATE_LLR:
                c.reason = (f"sounds synthetic (P = {c.l3:.2f}); a voiceprint cannot be "
                            f"built from AI-generated speech")
                self.store.log_event("synthetic_at_enrolment", "critical",
                                     user_id=user.user_id, detail={"l3": c.l3})
                continue
            c.accepted = True

        self._consistency(clips)
        ok = [c for c in clips if c.accepted]
        speech = sum(c.speech_s for c in ok)
        result = {"user_id": user.user_id, "clips": [c.public() for c in clips],
                  "n_samples": len(ok), "speech_s": speech}

        if len(ok) < MIN_CLIPS or speech < MIN_SPEECH_S:
            need = []
            if len(ok) < MIN_CLIPS:
                need.append(f"{MIN_CLIPS} good clips (have {len(ok)})")
            if speech < MIN_SPEECH_S:
                need.append(f"{MIN_SPEECH_S:.0f} s of speech in total (have {speech:.1f} s)")
            self.store.log_event("enrolment_failed", "info", user_id=user.user_id,
                                 detail={"reasons": [c.reason for c in clips if not c.accepted]})
            return result | {"enrolled": False, "mode": "none",
                             "error": "Enrolment not saved. Need " + " and ".join(need)
                                      + ". Record more clips: speak normally, close to the mic."}

        new = np.mean([c._embedding for c in ok], axis=0)
        new /= np.linalg.norm(new) + 1e-9

        mode = "new"
        if user.embedding is not None:
            # Reached only after a recent AUTHENTICATED check (see the top of
            # this method): clips that match are added, otherwise they replace.
            sim = float(user.embedding @ new)
            llr = float(self.cal["L1"].llr(sim)) if "L1" in self.cal else 0.0
            result["match_to_existing"] = {"cosine": sim, "llr": llr}
            mode = "update" if llr > 0 else "replace"

        if mode == "update":
            prev = self.store.enrollment_embeddings(user.user_id)
            allv = np.array(prev + [c._embedding for c in ok])
            centroid = allv.mean(axis=0)
        else:
            centroid = new
        centroid /= np.linalg.norm(centroid) + 1e-9
        ver = self.store.save_enrollment(user.user_id, centroid, [c.row() for c in clips],
                                         replace=(mode == "replace"))
        self.store.log_event(f"enrolment_{mode}", "info", user_id=user.user_id,
                             detail={"version": ver, "accepted": len(ok), "rejected": len(clips) - len(ok)})
        u = self.store.get_user(user.user_id)
        return result | {"enrolled": True, "mode": mode, "template_version": ver,
                         "n_template_samples": u.n_enroll}

    def _consistency(self, clips: list[ClipVerdict]) -> None:
        """Drop the worst-matching clip while it is evidence of another speaker."""
        cal = self.cal.get("L1")
        while True:
            ok = [c for c in clips if c.accepted]
            if len(ok) < 2:
                return
            E = np.array([c._embedding for c in ok])
            for i, c in enumerate(ok):
                rest = np.delete(E, i, axis=0).mean(axis=0)
                c.consistency = float(E[i] @ (rest / (np.linalg.norm(rest) + 1e-9)))
            worst = min(ok, key=lambda c: c.consistency)
            if cal is None or cal.llr(worst.consistency) > GATE_LLR:
                return
            if len(ok) == 2:
                # Two clips that disagree: no way to tell which one is right.
                for c in ok:
                    c.accepted = False
                    c.reason = "the two clips sound like different speakers"
                return
            worst.accepted = False
            worst.reason = (f"does not match the other clips (cosine {worst.consistency:.2f}); "
                            f"different speaker or very different conditions")
