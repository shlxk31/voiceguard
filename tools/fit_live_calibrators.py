"""
tools/fit_live_calibrators.py

Refits the L1, L2 and L3 calibrators for the LIVE pipeline and measures each
layer on held-out data. Writes:

    models/calibrators_live.json      -- loaded by the apps
    results/live_calibration.json     -- every metric quoted in the report

    .venv/bin/python tools/fit_live_calibrators.py            (~5-8 min, CPU)
    .venv/bin/python tools/fit_live_calibrators.py --reuse    (re-fit from cache)

WHY THE EXISTING CALIBRATORS COULD NOT BE KEPT
  * L1 was fitted on ASVspoof studio audio only. On browser captures from one
    laptop in one room, different speakers reach cosine ~0.50 (the channel is
    shared) where studio impostors sit near 0.1. The studio calibrator put the
    neutral point at 0.55, so a same-room impostor read as "no evidence"
    rather than as evidence against.
  * L3 was fitted on the ORIGINAL AASIST-L's scores and applied to the
    DOMAIN-ADAPTED checkpoint -- a different model with a different score
    distribution.
  * L2 was fitted on its own 15 training pairs, so its calibrator believed the
    detector's in-session 100% accuracy.

DATA, AND HOW IT IS SPLIT (every split is speaker- or session-disjoint)
  Studio  ASVspoof 2019 LA. DEV = the dev partition's speakers, EVAL = the
          eval partition's speakers (disjoint by construction). L3 EVAL also
          contains attack types A07-A19, none of which appear in DEV.
  Browser data/captures. The only folder with trustworthy speaker labels is
          `adapt` (35 clips, one speaker, one session). Other users' folders
          contain clips from shared sessions, so they are used only where a
          label of "live human speech" is all that is needed (L2, L3) and as
          impostors against `adapt` (any label noise there makes the measured
          false-acceptance rate pessimistic, never optimistic).
          L1:  `adapt` clips alternate DEV/EVAL; impostors DEV = atharva,
               EVAL = damo + demo.
          L2/L3 genuine: DEV sessions = adapt + shlok, EVAL = atharva + damo + demo.
          Exact re-submissions are removed first (they are replay attacks,
          not genuine trials).

KNOWN LIMITATIONS, QUOTED WITH THE NUMBERS
  * The domain-adapted L3 checkpoint was fine-tuned on `adapt` captures, so
    L3 DEV genuine scores are partly in-sample. EVAL sessions are not.
  * L2 has only 15 playback clips in total, all from the session it was
    trained on. Its detection rate below is IN-SAMPLE; only its false-alarm
    rate on other sessions is a genuine held-out measurement.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.auth import signal  # noqa: E402
from src.detector.metrics import compute_eer  # noqa: E402
from src.risk.calibration import ScoreCalibrator, load_calibrators  # noqa: E402

LA = ROOT / "data" / "raw" / "asvspoof2019_la"
CAP = ROOT / "data" / "captures"
CACHE = ROOT / "results" / "cache" / "live_calibration_scores.json"
OUT_CAL = ROOT / "models" / "calibrators_live.json"
OUT_RES = ROOT / "results" / "live_calibration.json"
SEED = 7
#: LLR at which a layer's evidence is treated as a hard security gate by the
#: assessment engine (odds of 10:1 in favour of attack). Reported here so the
#: gate's false-alarm rate on held-out genuine audio is measured, not assumed.
GATE_LLR = -2.3
DEV_SESSIONS, EVAL_SESSIONS = ("adapt", "shlok"), ("atharva", "damo", "demo")


def la_protocol(part: str):
    name = {"dev": "dev.trl", "eval": "eval.trl"}[part]
    rows = [l.split() for l in open(LA / "ASVspoof2019_LA_cm_protocols" / f"ASVspoof2019.LA.cm.{name}.txt")]
    folder = LA / f"ASVspoof2019_LA_{part}" / "flac"
    return [(r[0], folder / f"{r[1]}.flac", r[3], r[4]) for r in rows]


def load_flac(p: Path) -> np.ndarray:
    return sf.read(p)[0].astype(np.float32)


def browser_clips():
    """Unique live browser clips (webm) plus the playback set."""
    seen_sha, seen_emb, live, playback = set(), [], [], []
    for p in sorted(CAP.rglob("*.webm")):
        user, kind = p.parts[-3], p.parts[-2]
        d = signal.decode(p.read_bytes())
        e = signal.embed(d.audio)
        if kind == "playback":
            playback.append({"path": str(p.relative_to(ROOT)), "user": user, "kind": kind,
                             "audio": d.audio, "emb": e})
            continue
        if d.sha256 in seen_sha or any(float(e @ s) >= 0.985 for s in seen_emb):
            continue
        seen_sha.add(d.sha256)
        seen_emb.append(e)
        live.append({"path": str(p.relative_to(ROOT)), "user": user, "kind": kind,
                     "audio": d.audio, "emb": e})
    return live, playback


def score_everything() -> dict:
    rng = np.random.default_rng(SEED)
    out = {"l1": {}, "l3": {}, "l2": {}}

    # ---------------- browser ------------------------------------------------
    live, playback = browser_clips()
    print(f"browser: {len(live)} unique live clips, {len(playback)} playback clips")
    for c in live + playback:
        c["l3"] = signal.l3_score(c["audio"])[0]
        c["l2"] = signal.l2_score(c["audio"])[0]
        c["dur"] = len(c["audio"]) / signal.SAMPLE_RATE

    adapt = [c for c in live if c["user"] == "adapt"]
    enrol = [c for c in adapt if c["kind"] == "live"][:3]
    tmpl = np.mean([c["emb"] for c in enrol], axis=0)
    tmpl /= np.linalg.norm(tmpl)
    rest = [c for c in adapt if c not in enrol]
    for split, gen, imp_users in (("dev", rest[0::2], ("atharva",)),
                                  ("eval", rest[1::2], ("damo", "demo"))):
        imp = [c for c in live if c["user"] in imp_users]
        out["l1"][f"browser_{split}"] = {
            "genuine": [float(c["emb"] @ tmpl) for c in gen],
            "impostor": [float(c["emb"] @ tmpl) for c in imp]}

    for split, sess in (("dev", DEV_SESSIONS), ("eval", EVAL_SESSIONS)):
        out["l3"][f"browser_{split}"] = {"genuine": [c["l3"] for c in live if c["user"] in sess]}
        out["l2"][f"browser_{split}"] = {
            "genuine": [c["l2"] for c in live if c["user"] in sess and c["l2"] is not None],
            "attack": [c["l2"] for c in playback if c["l2"] is not None]}
    out["browser_l3_attack_note"] = "no synthetic speech was ever recorded through the browser"

    # ---------------- studio (ASVspoof 2019 LA) ------------------------------
    for part in ("dev", "eval"):
        proto = la_protocol(part)
        bona = [r for r in proto if r[3] == "bonafide"]
        spoof = [r for r in proto if r[3] == "spoof"]
        # L1: per-speaker enrolment of 3 clips, 5 genuine tests, 5 impostor tests
        by_spk: dict[str, list] = {}
        for r in bona:
            by_spk.setdefault(r[0], []).append(r)
        spks = sorted(s for s, v in by_spk.items() if len(v) >= 10)
        spks = list(rng.choice(spks, size=min(20, len(spks)), replace=False))
        emb_cache: dict[str, np.ndarray] = {}

        def emb(path):
            k = str(path)
            if k not in emb_cache:
                emb_cache[k] = signal.embed(load_flac(path))
            return emb_cache[k]

        gen, imp = [], []
        for s in spks:
            clips = by_spk[s]
            idx = rng.permutation(len(clips))
            c = np.mean([emb(clips[i][1]) for i in idx[:3]], axis=0)
            c /= np.linalg.norm(c)
            gen += [float(emb(clips[i][1]) @ c) for i in idx[3:8]]
            others = [r for o in spks if o != s for r in by_spk[o][:3]]
            for j in rng.choice(len(others), size=5, replace=False):
                imp.append(float(emb(others[j][1]) @ c))
        out["l1"][f"studio_{part}"] = {"genuine": gen, "impostor": imp}
        print(f"studio {part}: L1 {len(gen)} genuine / {len(imp)} impostor trials")

        # L3: bona fide vs spoof, stratified across attack types
        bsel = [bona[i] for i in rng.choice(len(bona), 120, replace=False)]
        attacks = sorted({r[2] for r in spoof})
        per = max(1, 240 // len(attacks))
        ssel = []
        for a in attacks:
            pool = [r for r in spoof if r[2] == a]
            ssel += [pool[i] for i in rng.choice(len(pool), min(per, len(pool)), replace=False)]
        out["l3"][f"studio_{part}"] = {
            "genuine": [signal.l3_score(load_flac(r[1]))[0] for r in bsel],
            "attack": [signal.l3_score(load_flac(r[1]))[0] for r in ssel],
            "attack_types": [r[2] for r in ssel]}
        print(f"studio {part}: L3 {len(bsel)} bona fide / {len(ssel)} spoof ({', '.join(attacks)})")
    return out


# ------------------------------------------------------------------ metrics --
def rates(cal: ScoreCalibrator, genuine, attack) -> dict:
    g = cal.llr(np.asarray(genuine, float)) if len(genuine) else np.array([])
    a = cal.llr(np.asarray(attack, float)) if len(attack) else np.array([])
    d = {"n_genuine": int(len(g)), "n_attack": int(len(a))}
    if len(g):
        d["FRR_at_llr0"] = float(np.mean(g < 0))
        d["gate_false_alarm"] = float(np.mean(g <= GATE_LLR))
        d["genuine_llr_median"] = float(np.median(g))
    if len(a):
        d["FAR_at_llr0"] = float(np.mean(a >= 0))
        d["gate_detection"] = float(np.mean(a <= GATE_LLR))
        d["attack_llr_median"] = float(np.median(a))
    if len(g) and len(a):
        d["EER"] = compute_eer(-g, -a)[0]
    return d


def fit_layer(layer, dev_sets, *, higher_is_genuine):
    """Pool dev sets, weighting each (set, class) so every domain counts equally."""
    s, y, w = [], [], []
    for gen, att in dev_sets:
        for vals, label in ((gen, True), (att, False)):
            if len(vals):
                s += list(vals)
                y += [label] * len(vals)
                w += [1.0 / len(vals)] * len(vals)
    w = np.asarray(w)
    return ScoreCalibrator.fit(np.asarray(s), np.asarray(y), higher_is_genuine=higher_is_genuine,
                               layer_id=layer, sample_weight=w * len(w) / w.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", action="store_true", help="re-fit from cached scores")
    a = ap.parse_args()

    if a.reuse and CACHE.exists():
        S = json.loads(CACHE.read_text())
    else:
        S = score_everything()
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(S))

    l1, l2, l3 = S["l1"], S["l2"], S["l3"]
    cals = {
        "L1": fit_layer("L1", [(l1["studio_dev"]["genuine"], l1["studio_dev"]["impostor"]),
                               (l1["browser_dev"]["genuine"], l1["browser_dev"]["impostor"])],
                        higher_is_genuine=True),
        "L3": fit_layer("L3", [(l3["studio_dev"]["genuine"], l3["studio_dev"]["attack"]),
                               (l3["browser_dev"]["genuine"], [])],
                        higher_is_genuine=False),
        "L2": fit_layer("L2", [(l2["browser_dev"]["genuine"], l2["browser_dev"]["attack"])],
                        higher_is_genuine=False),
    }
    old = load_calibrators(ROOT / "models" / "calibrators.json")
    if "L4" in old:
        cals["L4"] = old["L4"]          # L4 is unchanged; see tools/fit_l4_calibrator.py

    res = {"gate_llr": GATE_LLR, "calibrators": {k: v.to_dict() for k, v in cals.items()},
           "layers": {}}
    for layer, sets in (("L1", l1), ("L2", l2), ("L3", l3)):
        res["layers"][layer] = {}
        for name, d in sets.items():
            if not isinstance(d, dict):
                continue
            gen = d.get("genuine", [])
            att = d.get("impostor", d.get("attack", []))
            res["layers"][layer][name] = {"new": rates(cals[layer], gen, att)}
            if layer in old:
                res["layers"][layer][name]["old"] = rates(old[layer], gen, att)
    # Per-attack L3 detection on the unseen eval attacks.
    ev = l3["studio_eval"]
    llr = cals["L3"].llr(np.asarray(ev["attack"], float))
    res["layers"]["L3"]["studio_eval_per_attack"] = {
        t: {"n": int(np.sum(np.array(ev["attack_types"]) == t)),
            "detected_at_llr0": float(np.mean(llr[np.array(ev["attack_types"]) == t] < 0))}
        for t in sorted(set(ev["attack_types"]))}
    # L1 operating range: what the evidence can and cannot say.
    res["layers"]["L1"]["llr_at_cosine"] = {f"{c:.2f}": float(cals["L1"].llr(c))
                                           for c in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)}

    OUT_CAL.write_text(json.dumps({k: v.to_dict() for k, v in cals.items()}, indent=2))
    OUT_RES.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {OUT_CAL.relative_to(ROOT)} and {OUT_RES.relative_to(ROOT)}\n")
    for layer, d in res["layers"].items():
        for name, v in d.items():
            if isinstance(v, dict) and "new" in v:
                n, o = v["new"], v.get("old", {})
                print(f"{layer} {name:14s} new: " + " ".join(
                    f"{k}={n[k]:.3f}" if isinstance(n[k], float) else f"{k}={n[k]}" for k in n)
                    + (f"\n{'':18s} old: EER={o.get('EER', float('nan')):.3f} "
                       f"FRR0={o.get('FRR_at_llr0', float('nan')):.3f} "
                       f"FAR0={o.get('FAR_at_llr0', float('nan')):.3f}" if o else ""))
    print("L1 LLR at cosine:", {k: round(v, 2) for k, v in res["layers"]["L1"]["llr_at_cosine"].items()})


if __name__ == "__main__":
    main()
