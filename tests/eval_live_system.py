"""
tests/eval_live_system.py

End-to-end evaluation of the live authentication system: real model
inference, real recordings, the exact code path the web app runs
(src/auth/signal.py -> src/auth/service.py -> src/risk/assessment.py),
against a throw-away database.

    .venv/bin/python tests/eval_live_system.py          (~6-10 min, CPU)

Writes results/live_system_eval.json and prints the tables quoted in
docs/LIVE_SYSTEM_REPORT.md.

SCENARIOS
  S1  genuine user, live browser mic         `adapt` clips not used for enrolment
  S2  genuine user, other conditions         S1 through Opus 8 kbps + 5% loss;
                                             S1 + noise at 10 dB SNR; the same
                                             speaker on an iPhone (recordings/live)
  S3  unregistered person                    other users' browser clips; other
                                             ASVspoof speakers vs a studio enrolment
  S4  replay                                 S1 clips re-submitted (digital replay);
                                             the 15 loudspeaker playback clips
  S5  poor quality                           S1 + noise at 0 dB SNR; S1 clipped hard
  S6  short / incomplete                     S1 cut to 0.6 s; 3 s of room tone
  S7  synthetic voice                        ASVspoof eval spoofs (A07-A19) aimed at
                                             speakers enrolled from their bona fide audio

BASELINE
Every clip is also scored by the system as it was before this work: full-clip
embedding, zero-padded L2, the original calibrators, and the weakest-link
ALLOW/CHALLENGE/DENY policy at Rs.5,000 -- the stake that system applied to
any request without a priced amount (risk/stake.py, offline). "AUTH" for the
baseline means ALLOW. The new system has no stake input at all.

LABEL CAVEATS (repeated in the report)
  * Only the `adapt` folder has a trustworthy single-speaker label. Other
    users' folders contain shared-session clips, so S3-browser may contain the
    enrolled speaker's own voice; its false-acceptance rate is an upper bound.
  * The iPhone recordings are attributed to the same speaker from the
    project's notes, not verified.
  * The loudspeaker playback clips are the L2 detector's own training data.
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cryptography.fernet import Fernet  # noqa: E402

from src.auth import signal  # noqa: E402
from src.auth.service import VoiceAuthService  # noqa: E402
from src.context.profile import ProfileStore  # noqa: E402
from src.context.vault import TemplateVault  # noqa: E402
from src.detector.liveness_l2 import LivenessDetector  # noqa: E402
from src.risk import assessment as A  # noqa: E402
from src.risk.calibration import load_calibrators  # noqa: E402
from src.risk.engine import DecisionEngine  # noqa: E402
from src.risk.fusion import FusionModel  # noqa: E402
from src.risk.policy import RiskPolicy, CostModel  # noqa: E402
from src.voip_sim.degrade import DegradationConfig, degrade  # noqa: E402
from tools.fit_live_calibrators import browser_clips, la_protocol, load_flac  # noqa: E402

BASELINE_STAKE = 5000.0
OUT = ROOT / "results" / "live_system_eval.json"
SEED = 11
VERDICTS = [A.AUTHENTICATED, A.MORE_VERIFICATION, A.INSUFFICIENT, A.REJECTED, A.SUSPICIOUS]


# ------------------------------------------------------------- baseline --
class Baseline:
    """The pre-existing pipeline, reproduced exactly for comparison."""

    def __init__(self):
        self.engine = DecisionEngine(load_calibrators(ROOT / "models" / "calibrators.json"),
                                     RiskPolicy(CostModel()))
        self.l2 = LivenessDetector()

    def embed(self, audio):
        import torch
        with torch.no_grad():
            e = signal.ecapa().encode_batch(torch.from_numpy(audio).unsqueeze(0))
        v = e.squeeze().cpu().numpy()
        return v / (np.linalg.norm(v) + 1e-9)

    def outcome(self, centroid, audio, stake):
        r = self.l2.score(audio)
        raw = {"L1": float(centroid @ self.embed(audio)),
               "L2": r.score if r.available else None,
               # the old wrapper's single first-4.04 s crop, not the new windowing
               "L3": signal.aasist().score(signal.level_normalise(audio)).score, "L4": None}
        return self.engine.decide(raw, stake).outcome


# --------------------------------------------------------------- system --
class System:
    def __init__(self, db: Path):
        self.store = ProfileStore(db, vault=TemplateVault(Fernet.generate_key()))
        self.cals = load_calibrators(ROOT / "models" / "calibrators_live.json")
        self.svc = VoiceAuthService(self.store, self.cals)
        self.assessor = A.RiskAssessor(FusionModel(), self.cals)
        self.base = Baseline()
        self.base_centroids: dict[str, np.ndarray] = {}

    def user(self, uid, clips_audio: list[np.ndarray], wav_bytes=None):
        self.store.create_user(uid, uid)
        u = self.store.get_user(uid)
        blobs = wav_bytes or [to_wav(a) for a in clips_audio]
        res = self.svc.enroll(u, blobs)
        c = np.mean([self.base.embed(signal.decode(b).audio) for b in blobs], axis=0)
        self.base_centroids[uid] = c / np.linalg.norm(c)
        return res

    def attempt(self, uid, decoded: signal.DecodedAudio, *, log=True, baseline=True) -> dict:
        u = self.store.get_user(uid)
        t = time.perf_counter()
        a = signal.analyse(decoded)
        replay = self.svc.replay(a)
        raw = {"L1": self.svc.similarity(u, a), "L2": a.l2, "L3": a.l3, "L4": None}
        d = self.assessor.assess(raw, l3_orig=a.l3_orig, integrity=a.integrity, replay=replay,
                                 model_errors=a.model_errors)
        out = {"raw": raw | {"L3_orig": a.l3_orig}, "integrity": a.integrity.quality,
               "verdict": d.verdict, "fused": d.this_utterance_llr,
               "rule": d.reasons[0]["rule"] if d.reasons else "",
               "ms": (time.perf_counter() - t) * 1000,
               "llr": {e.layer_id: e.llr for e in d.evidence if e.available}}
        if log:
            self.store.log_attempt(
                request_id="eval", user_id=uid, kind="eval", verdict=d.verdict,
                outcome=d.outcome, fused_llr=d.fused_llr, stake=0, layers={}, reasons=[],
                integrity={}, audio_sha256=decoded.sha256 if a.integrity.usable else "",
                fingerprint=a.embedding if a.integrity.usable else None, processing_ms=0)
        if baseline:
            out["baseline"] = self.base.outcome(self.base_centroids[uid], decoded.audio, BASELINE_STAKE)
        return out


def to_wav(audio: np.ndarray) -> bytes:
    import io
    import soundfile as sf
    b = io.BytesIO()
    sf.write(b, audio, signal.SAMPLE_RATE, format="WAV", subtype="PCM_16")
    return b.getvalue()


def add_noise(audio, snr_db, rng):
    p = np.mean(audio ** 2)
    n = rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), len(audio))
    return (audio + n).astype(np.float32)


# ------------------------------------------------------------ reporting --
def summarise(rows: list[dict]) -> dict:
    v = Counter(r["verdict"] for r in rows)
    b = Counter(r["baseline"] for r in rows if "baseline" in r)
    return {"n": len(rows), "verdicts": {k: v.get(k, 0) for k in VERDICTS},
            "baseline": {k: b.get(k, 0) for k in ("ALLOW", "CHALLENGE", "DENY")},
            "mean_ms": float(np.mean([r["ms"] for r in rows])) if rows else 0.0}


def main():
    rng = np.random.default_rng(SEED)
    tmp = Path(tempfile.mkdtemp(prefix="vg_eval_"))
    S = System(tmp / "eval.db")
    R: dict = {"scenarios": {}, "enrolment_tests": {}, "notes": []}

    print("loading browser captures ...", flush=True)
    live, playback = browser_clips()
    adapt = [c for c in live if c["user"] == "adapt"]
    enrol = [c for c in adapt if c["kind"] == "live"][:4]
    genuine = [c for c in adapt if c not in enrol]
    others = [c for c in live if c["user"] in ("atharva", "damo", "demo")]
    raw_bytes = {str(c["path"]): (ROOT / c["path"]).read_bytes() for c in enrol}

    # ------------------------------------------------ enrolment pipeline --
    print("enrolment tests ...", flush=True)
    E = R["enrolment_tests"]
    # Separate database: clips enrolled here must not become replay
    # fingerprints for the scenarios below.
    X = System(tmp / "aux.db")
    X.store.create_user("t_dup", "t_dup")
    b0 = raw_bytes[enrol[0]["path"]]
    E["duplicate_clip"] = X.svc.enroll(X.store.get_user("t_dup"), [b0, b0, b0])
    X.store.create_user("t_silent", "t_silent")
    E["silent_clips"] = X.svc.enroll(X.store.get_user("t_silent"),
                                     [to_wav(rng.normal(0, 1e-4, 64000).astype(np.float32))] * 1
                                     + [to_wav(np.zeros(64000, np.float32))] * 2)
    X.store.create_user("t_mixed", "t_mixed")
    E["mixed_speakers"] = X.svc.enroll(
        X.store.get_user("t_mixed"),
        [to_wav(c["audio"]) for c in genuine[:3]] + [to_wav(others[0]["audio"])])

    E["genuine"] = S.user("adapt", [], wav_bytes=list(raw_bytes.values()))
    print("  genuine enrolment:", E["genuine"]["enrolled"], E["genuine"]["mode"],
          [c["reason"] for c in E["genuine"]["clips"] if not c["accepted"]], flush=True)
    # Changing an existing voiceprint needs a recent AUTHENTICATED check.
    E["reenrol_other_speaker"] = S.svc.enroll(S.store.get_user("adapt"),
                                              [to_wav(c["audio"]) for c in others[:4]])
    E["reenrol_same_speaker_unverified"] = S.svc.enroll(S.store.get_user("adapt"),
                                                        [to_wav(c["audio"]) for c in genuine[-3:]])
    v = S.attempt("adapt", signal.from_array(genuine[-4]["audio"]), baseline=False)
    R["notes"].append(f"verification before the template update: {v['verdict']}")
    E["reenrol_same_speaker_after_verification"] = S.svc.enroll(
        S.store.get_user("adapt"), [to_wav(c["audio"]) for c in genuine[-3:]])
    for k, v in E.items():
        print(f"  {k:24s} enrolled={v['enrolled']} mode={v['mode']} "
              f"kept={v['n_samples']}/{len(v['clips'])} "
              f"{v.get('error', '')[:90]}", flush=True)
    # genuine[-4] was used to verify and genuine[-3:] were added to the template.
    genuine = genuine[:-4]

    sc = R["scenarios"]

    def run(name, items, uid="adapt", log=True):
        rows = []
        for d in items:
            rows.append(S.attempt(uid, d, log=log))
        sc[name] = {"summary": summarise(rows), "rows": rows}
        s = sc[name]["summary"]
        print(f"  {name:36s} n={s['n']:3d} {s['verdicts']} | baseline {s['baseline']}", flush=True)
        return rows

    print("scenarios ...", flush=True)
    run("S1 genuine live", [signal.from_array(c["audio"]) for c in genuine])
    run("S2a genuine opus8k+5%loss",
        [signal.from_array(degrade(c["audio"], 16000, DegradationConfig(bitrate_kbps=8, packet_loss_rate=0.05)).astype(np.float32))
         for c in genuine], log=False)
    run("S2b genuine +noise 10dB", [signal.from_array(add_noise(c["audio"], 10, rng)) for c in genuine], log=False)
    iphone = sorted((ROOT / "recordings" / "live").glob("*.m4a"))
    run("S2c same speaker on iPhone (assumed)", [signal.decode(p.read_bytes()) for p in iphone])
    run("S3a other browser users", [signal.from_array(c["audio"]) for c in others])
    run("S4a digital replay (re-submitted)", [signal.from_array(c["audio"]) for c in genuine[:10]]
        + [signal.decode(b) for b in raw_bytes.values()], log=False)
    run("S4b loudspeaker playback", [signal.from_array(c["audio"]) for c in playback], log=False)
    run("S5a genuine +noise 0dB", [signal.from_array(add_noise(c["audio"], 0, rng)) for c in genuine], log=False)
    run("S5b genuine clipped", [signal.from_array(np.clip(c["audio"] * 40, -1, 1)) for c in genuine], log=False)
    run("S6a cut to 0.6 s", [signal.from_array(c["audio"][:9600]) for c in genuine], log=False)
    run("S6b room tone only", [signal.from_array(add_noise(np.zeros(48000, np.float32) + 1e-4, 0, rng) * 0.01)
                               for _ in range(5)], log=False)

    # ------------------------------------------------ studio: S3b + S7 --
    print("studio speakers ...", flush=True)
    proto = la_protocol("eval")
    by: dict[str, dict[str, list]] = {}
    for spk, path, attack, label in proto:
        by.setdefault(spk, {"bona": [], "spoof": []})["bona" if label == "bonafide" else "spoof"].append(path)
    spks = [s for s in sorted(by) if len(by[s]["bona"]) >= 11 and len(by[s]["spoof"]) >= 20]
    spks = list(rng.choice(spks, 5, replace=False))
    g7, s7, i7 = [], [], []
    for spk in spks:
        bona = [by[spk]["bona"][i] for i in rng.permutation(len(by[spk]["bona"]))]
        res = S.user(spk, [load_flac(p) for p in bona[:6]])
        if not res["enrolled"]:
            R["notes"].append(f"studio speaker {spk} failed enrolment: {res.get('error')}")
            continue
        for p in bona[6:11]:
            g7.append(S.attempt(spk, signal.from_array(load_flac(p))))
        for i in rng.choice(len(by[spk]["spoof"]), 10, replace=False):
            s7.append(S.attempt(spk, signal.from_array(load_flac(by[spk]["spoof"][i])), log=False))
        other = [o for o in spks if o != spk]
        for o in other:
            i7.append(S.attempt(spk, signal.from_array(load_flac(by[o]["bona"][-1])), log=False))
    for name, rows in (("S1b genuine studio", g7), ("S3b other studio speakers", i7),
                       ("S7 synthetic (ASVspoof A07-A19)", s7)):
        sc[name] = {"summary": summarise(rows), "rows": rows}
        s = sc[name]["summary"]
        print(f"  {name:36s} n={s['n']:3d} {s['verdicts']} | baseline {s['baseline']}", flush=True)

    # ------------------------------------------------------ reproducibility --
    d = signal.from_array(genuine[0]["audio"])
    a1, a2 = signal.analyse(d), signal.analyse(d)
    R["reproducible"] = bool(a1.l3 == a2.l3 and a1.l2 == a2.l2 and np.allclose(a1.embedding, a2.embedding))

    # ------------------------------------------------------ headline rates --
    groups = {
        "genuine": ["S1 genuine live", "S1b genuine studio", "S2a genuine opus8k+5%loss",
                    "S2b genuine +noise 10dB", "S2c same speaker on iPhone (assumed)"],
        "impostor": ["S3a other browser users", "S3b other studio speakers"],
        "replay": ["S4a digital replay (re-submitted)", "S4b loudspeaker playback"],
        "synthetic": ["S7 synthetic (ASVspoof A07-A19)"],
        "bad_audio": ["S5a genuine +noise 0dB", "S5b genuine clipped", "S6a cut to 0.6 s",
                      "S6b room tone only"],
    }
    R["headline"] = {}
    for g, names in groups.items():
        rows = [r for n in names for r in sc[n]["rows"]]
        v = Counter(r["verdict"] for r in rows)
        b = Counter(r["baseline"] for r in rows)
        n = len(rows)
        R["headline"][g] = {"n": n, **{k: v[k] / n for k in VERDICTS},
                            "baseline_ALLOW": b["ALLOW"] / n, "baseline_CHALLENGE": b["CHALLENGE"] / n,
                            "baseline_DENY": b["DENY"] / n}
    R["confusion"] = {g: dict(Counter(r["verdict"] for n in names for r in sc[n]["rows"]))
                      for g, names in groups.items()}
    R["mean_processing_ms"] = float(np.mean([r["ms"] for s in sc.values() for r in s["rows"]]))

    OUT.write_text(json.dumps(R, indent=1, default=float))
    print(f"\nwrote {OUT.relative_to(ROOT)}  (reproducible: {R['reproducible']}, "
          f"mean processing {R['mean_processing_ms']:.0f} ms/attempt excl. ASR)\n")
    short = {A.AUTHENTICATED: "AUTH", A.MORE_VERIFICATION: "MORE", A.INSUFFICIENT: "QUAL",
             A.REJECTED: "REJ", A.SUSPICIOUS: "SUSP"}
    for g, x in R["headline"].items():
        print(f"  {g:10s} n={x['n']:3d}  " + "  ".join(f"{short[k]} {x[k]*100:5.1f}%" for k in VERDICTS)
              + f"   | baseline ALLOW {x['baseline_ALLOW']*100:5.1f}% CHAL {x['baseline_CHALLENGE']*100:5.1f}%"
              f" DENY {x['baseline_DENY']*100:5.1f}%")


if __name__ == "__main__":
    main()
