"""
tools/fusion_experiment.py

Does a TRAINED fusion of ECAPA-TDNN and AASIST-L beat the individual models
and the project's original hand-designed weakest-link rule?

    .venv/bin/python tools/fusion_features.py ...   (see that file; ~1 h CPU)
    .venv/bin/python tools/fusion_experiment.py     (~2 min)

Writes results/fusion_experiment.json and models/fusion_model.json.

PROTOCOL (ASVspoof 2019 LA, SASV setting)
  positive class   bona fide speech of the claimed (target) speaker
  negative class   bona fide speech of another speaker (zero-effort impostor)
                   + spoofed speech aimed at the target (A01-A06 dev, A07-A19 eval)
  train            dev partition only; hyperparameters by 5-fold
                   GroupKFold on dev, grouped by claimed speaker
  test             eval partition, touched once; speakers disjoint from dev,
                   attacks unseen in dev
  operating point  threshold chosen on dev out-of-fold scores for FAR = 1%
                   (over all negatives), then frozen and applied to eval

METRICS
  SASV-EER   target vs (non-target + spoof)    -- the headline
  SV-EER     target vs non-target              -- speaker verification only
  SPF-EER    target vs spoof                   -- spoofing robustness
  Cllr       calibration + discrimination of the output LLR (lower is better;
             1.0 = uninformative, 0 = perfect)
  FAR/FRR    at the frozen dev threshold
  95% CI     speaker-level bootstrap on eval (1000 resamples)

SYSTEMS
  ECAPA alone, AASIST-original alone, AASIST-adapted alone, the weakest-link
  rule (min of per-model calibrated LLRs, calibrators fitted on dev), and
  Logistic Regression / Random Forest / Gradient Boosting on several feature
  sets. Feature sets separate the original and adapted AASIST so the value
  of each is measured, not assumed.

WHAT THIS IS NOT
A studio-audio benchmark. It contains no replay attacks (LA has none), so L2
is not a fusion feature, and it says nothing on its own about browser audio.
The browser sanity check at the end uses the project's own captures, whose
limitations are stated next to the numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.detector.metrics import compute_eer  # noqa: E402
from src.risk.calibration import ScoreCalibrator  # noqa: E402

warnings.filterwarnings("ignore")
CACHE = ROOT / "results" / "cache"
OUT = ROOT / "results" / "fusion_experiment.json"
MODEL_OUT = ROOT / "models" / "fusion_model.json"
TARGET_FAR = 0.01
EPS = 1e-6
SEED = 0

FEATURE_SETS = {
    "ecapa+orig": ["cos", "lo_orig"],
    "ecapa+adapt": ["cos", "lo_adapt"],
    "ecapa+orig+adapt": ["cos", "lo_orig", "lo_adapt"],
    "ecapa+orig+adapt+quality": ["cos", "lo_orig", "lo_adapt", "speech_s", "snr_db"],
}


def _exists(name):
    return (CACHE / f"{name}.npz").exists() or any(CACHE.glob(f"{name}.part*of*.npz"))


def load(name):
    """Load a feature file, merging parallel shards (fusion_features.py --part)."""
    paths = [CACHE / f"{name}.npz"] if (CACHE / f"{name}.npz").exists() \
        else sorted(CACHE.glob(f"{name}.part*of*.npz"))
    parts = [np.load(p, allow_pickle=False) for p in paths]
    d = {k: np.concatenate([q[k] for q in parts]) for k in ("X", "speaker", "attack", "kind")}
    cols = list(parts[0]["cols"])
    X = {c: d["X"][:, i] for i, c in enumerate(cols)}
    for k, src in (("lo_orig", "p_orig"), ("lo_adapt", "p_adapt")):
        p = np.clip(X[src], EPS, 1 - EPS)
        X[k] = np.log((1 - p) / p)          # log-odds of BONA FIDE: higher = more genuine
    kind = d["kind"]
    return {"X": X, "y": (kind == "target").astype(int), "kind": kind,
            "speaker": d["speaker"], "attack": d["attack"]}


def mat(D, cols):
    return np.column_stack([D["X"][c] for c in cols])


def eers(score, D):
    t, n, s = (D["kind"] == k for k in ("target", "nontarget", "spoof"))
    e = lambda neg: compute_eer(-score[t], -score[neg])[0]  # noqa: E731 (higher = genuine)
    return {"SASV_EER": e(n | s), "SV_EER": e(n), "SPF_EER": e(s)}


def cllr(llr, y):
    """Cllr in bits (Brummer). LLRs must be log-likelihood ratios, not posteriors."""
    tar, non = llr[y == 1], llr[y == 0]
    return float(0.5 * (np.mean(np.log2(1 + np.exp(-tar))) + np.mean(np.log2(1 + np.exp(non)))))


def threshold_at_far(score, y, far=TARGET_FAR):
    neg = np.sort(score[y == 0])
    return float(neg[int(np.ceil((1 - far) * len(neg))) - 1])


def op_rates(score, D, thr):
    t, n, s = (D["kind"] == k for k in ("target", "nontarget", "spoof"))
    return {"FRR": float(np.mean(score[t] < thr)), "FAR_nontarget": float(np.mean(score[n] >= thr)),
            "FAR_spoof": float(np.mean(score[s] >= thr)), "FAR_all": float(np.mean(score[n | s] >= thr))}


def bootstrap_ci(score, D, n=1000):
    rng = np.random.default_rng(SEED)
    spks = np.unique(D["speaker"])
    vals = []
    for _ in range(n):
        pick = rng.choice(spks, len(spks), replace=True)
        idx = np.concatenate([np.flatnonzero(D["speaker"] == s) for s in pick])
        sub = {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in D.items() if k != "X"}
        if (sub["kind"] == "target").any() and (sub["kind"] != "target").any():
            vals.append(compute_eer(-score[idx][sub["kind"] == "target"],
                                    -score[idx][sub["kind"] != "target"])[0])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def balanced_weights(y):
    w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    return w * len(w) / w.sum()


# --------------------------------------------------------------- models --
def make(kind, hp):
    if kind == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(C=hp["C"], max_iter=2000))
    if kind == "RF":
        return RandomForestClassifier(n_estimators=300, max_depth=hp["max_depth"],
                                      min_samples_leaf=hp["min_samples_leaf"], random_state=SEED, n_jobs=4)
    return GradientBoostingClassifier(n_estimators=hp["n_estimators"], learning_rate=hp["learning_rate"],
                                      max_depth=hp["max_depth"], random_state=SEED)


GRIDS = {
    "LR": [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)],
    "RF": [{"max_depth": d, "min_samples_leaf": l} for d in (3, 6, None) for l in (5, 20)],
    "GB": [{"n_estimators": n, "learning_rate": lr, "max_depth": d}
           for n in (100, 300) for lr in (0.03, 0.1) for d in (2, 3)],
}


def fit_predict(kind, hp, Xtr, ytr, Xte, groups):
    """Fit with balanced class weights; trees get grouped sigmoid calibration.
    Returns P(target) on Xte, at an effective training prior of 0.5, so
    logit(P) is an LLR."""
    w = balanced_weights(ytr)
    m = make(kind, hp)
    if kind == "LR":
        m.fit(Xtr, ytr, logisticregression__sample_weight=w)
    else:
        splits = list(GroupKFold(5).split(Xtr, ytr, groups))
        m = CalibratedClassifierCV(m, method="sigmoid", cv=splits)
        m.fit(Xtr, ytr, sample_weight=w)
    return np.clip(m.predict_proba(Xte)[:, 1], EPS, 1 - EPS), m


def oof(kind, hp, X, y, groups):
    out = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        out[te], _ = fit_predict(kind, hp, X[tr], y[tr], X[te], groups[tr])
    return out


def logit(p):
    return np.log(p / (1 - p))


# ------------------------------------------------------------ baselines --
def weakest_link(dev, ev):
    """The project's original rule: per-model calibrated LLR, fused by min."""
    t_n = np.isin(dev["kind"], ["target", "nontarget"])
    bona = dev["kind"] != "spoof"
    c1 = ScoreCalibrator.fit(dev["X"]["cos"][t_n], dev["y"][t_n].astype(bool), higher_is_genuine=True)
    c3 = ScoreCalibrator.fit(dev["X"]["lo_orig"], bona, higher_is_genuine=True)
    f = lambda D: np.minimum(c1.llr(D["X"]["cos"]), c3.llr(D["X"]["lo_orig"]))  # noqa: E731
    return f(dev), f(ev), (c1, c3)


def browser_check(score_fn, thr_acc, thr_rej, B):
    """Accept / reject / middle-band rates on the browser sanity set."""
    s = score_fn(B)
    out = {}
    for k in ("target", "nontarget", "playback", "iphone"):
        m = B["kind"] == k
        if m.any():
            out[k] = {"n": int(m.sum()), "accept": float(np.mean(s[m] >= thr_acc)),
                      "reject": float(np.mean(s[m] < thr_rej)),
                      "middle": float(np.mean((s[m] >= thr_rej) & (s[m] < thr_acc)))}
    return out


def export(name, R, dev):
    """Write the selected LR fusion model, with its dev-fixed thresholds."""
    sysr = R["systems"][name]
    if not name.startswith("LR "):
        raise SystemExit("runtime supports logistic regression only (risk/fusion.py)")
    cols = sysr["features"]
    X = mat(dev, cols)
    p, m = fit_predict("LR", sysr["hyperparameters"], X, dev["y"], X, dev["speaker"])
    sc, lr = m.named_steps["standardscaler"], m.named_steps["logisticregression"]
    oof_p = oof("LR", sysr["hyperparameters"], X, dev["y"], dev["speaker"])
    llr_oof = logit(oof_p)
    tau_acc = threshold_at_far(llr_oof, dev["y"])
    tau_rej = float(np.quantile(llr_oof[dev["y"] == 1], 0.01))
    cos_thr = threshold_at_far(dev["X"]["cos"], dev["y"])
    d = {"type": "logistic_regression", "features": cols,
         "scaler_mean": sc.mean_.tolist(), "scaler_scale": sc.scale_.tolist(),
         "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]), "train_prior": 0.5,
         "tau_accept_llr": tau_acc, "tau_reject_llr": tau_rej,
         "ecapa_only_cos_threshold": cos_thr,
         "hyperparameters": sysr["hyperparameters"],
         "source": "tools/fusion_experiment.py; ASVspoof 2019 LA dev (10 speakers), thresholds "
                   "from 5-fold speaker-grouped out-of-fold scores (accept: FAR 1%, reject: FRR 1%)",
         "eval": {k: sysr[k] for k in ("SASV_EER", "SV_EER", "SPF_EER", "Cllr", "CI95_SASV_EER")},
         "selected_because": R.get("selection_note", "")}
    MODEL_OUT.write_text(json.dumps(d, indent=2))
    print(f"exported {name} -> {MODEL_OUT.relative_to(ROOT)}: accept >= {tau_acc:+.2f}, "
          f"reject < {tau_rej:+.2f}, ECAPA-only cosine threshold {cos_thr:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="", help='system name to export, e.g. "LR [ecapa+orig+adapt]"')
    ap.add_argument("--note", default="", help="why it was selected (stored with the model)")
    ap.add_argument("--reuse", action="store_true",
                    help="export from the saved results/fusion_experiment.json instead of recomputing")
    args = ap.parse_args()
    if args.reuse:
        R = json.loads(OUT.read_text())
        R["selection_note"] = args.note or R.get("selection_note", "")
        OUT.write_text(json.dumps(R, indent=1, default=float))
        if args.export:
            export(args.export, R, load("fusion_dev_clean"))
        return
    dev, ev = load("fusion_dev_clean"), load("fusion_eval_clean")
    B = load("fusion_browser") if _exists("fusion_browser") else None
    conds = [c for c in ("opus8k_loss5", "noise10", "noise0")
             if _exists(f"fusion_eval_{c}_small")]
    ev_c = {c: load(f"fusion_eval_{c}_small") for c in conds}
    ev_c["clean"] = load("fusion_eval_clean_small") if _exists("fusion_eval_clean_small") else None
    dev_c = {c: load(f"fusion_dev_{c}_small") for c in conds if _exists(f"fusion_dev_{c}_small")}
    R = {"protocol": {"dev_trials": int(len(dev["y"])), "eval_trials": int(len(ev["y"])),
                      "dev_speakers": int(len(np.unique(dev["speaker"]))),
                      "eval_speakers": int(len(np.unique(ev["speaker"]))),
                      "target_far": TARGET_FAR, "conditions": conds},
         "systems": {}}

    def record(name, s_dev, s_ev, llr_ev=None, extra=None):
        thr = threshold_at_far(s_dev, dev["y"])
        r = {**eers(s_ev, ev), "CI95_SASV_EER": bootstrap_ci(s_ev, ev),
             "operating_point_dev_far1pct": op_rates(s_ev, ev, thr), "threshold": thr}
        if llr_ev is not None:
            r["Cllr"] = cllr(llr_ev, ev["y"])
        r.update(extra or {})
        R["systems"][name] = r
        print(f"{name:42s} SASV {r['SASV_EER']*100:5.2f}% [{r['CI95_SASV_EER'][0]*100:4.1f},"
              f"{r['CI95_SASV_EER'][1]*100:4.1f}]  SV {r['SV_EER']*100:5.2f}%  SPF {r['SPF_EER']*100:5.2f}%"
              + (f"  Cllr {r['Cllr']:.3f}" if "Cllr" in r else "")
              + f"  | FRR {r['operating_point_dev_far1pct']['FRR']*100:5.1f}%"
              f" FAR(non) {r['operating_point_dev_far1pct']['FAR_nontarget']*100:4.1f}%"
              f" FAR(spoof) {r['operating_point_dev_far1pct']['FAR_spoof']*100:4.1f}%", flush=True)

    print("\n== individual models (eval, unseen speakers + attacks) ==")
    for name, col in (("ECAPA cosine alone", "cos"), ("AASIST original alone", "lo_orig"),
                      ("AASIST adapted alone", "lo_adapt")):
        record(name, dev["X"][col], ev["X"][col])

    print("\n== original hand-designed rule ==")
    wd, we, (c1, c3) = weakest_link(dev, ev)
    record("weakest-link min(LLR_ECAPA, LLR_AASIST-orig)", wd, we, llr_ev=we)
    if B is not None:
        R["systems"]["ECAPA cosine alone"]["browser"] = browser_check(
            lambda D: D["X"]["cos"], threshold_at_far(dev["X"]["cos"], dev["y"]), -np.inf, B)
        R["systems"]["weakest-link min(LLR_ECAPA, LLR_AASIST-orig)"]["browser"] = browser_check(
            lambda D: np.minimum(c1.llr(D["X"]["cos"]), c3.llr(D["X"]["lo_orig"])),
            threshold_at_far(wd, dev["y"]), -np.inf, B)
        for k in ("ECAPA cosine alone", "weakest-link min(LLR_ECAPA, LLR_AASIST-orig)"):
            print(f"      browser [{k}]: " + "  ".join(
                f"{a} acc {v['accept']*100:4.0f}% (n={v['n']})" for a, v in R["systems"][k]["browser"].items()))
        R["browser_feature_medians"] = {
            k: {c: float(np.median(B["X"][c][B["kind"] == k])) for c in ("cos", "p_orig", "p_adapt", "snr_db")}
            for k in ("target", "nontarget", "playback", "iphone")}
        print("      browser medians:", R["browser_feature_medians"])

    print("\n== trained fusion ==")
    groups = dev["speaker"]
    best = {}
    for fs, cols in FEATURE_SETS.items():
        Xd, Xe = mat(dev, cols), mat(ev, cols)
        for kind in ("LR", "RF", "GB"):
            cv = []
            for hp in GRIDS[kind]:
                s = oof(kind, hp, Xd, dev["y"], groups)
                cv.append((compute_eer(-s[dev["y"] == 1], -s[dev["y"] == 0])[0], hp, s))
            cv_eer, hp, s_oof = min(cv, key=lambda t: t[0])
            p_ev, model = fit_predict(kind, hp, Xd, dev["y"], Xe, groups)
            name = f"{kind} [{fs}]"
            thr_p = threshold_at_far(s_oof, dev["y"])
            thr_r = float(np.quantile(s_oof[dev["y"] == 1], 0.01))
            extra = {"hyperparameters": hp, "dev_cv_SASV_EER": cv_eer, "features": cols,
                     "reject_threshold_frr1pct": thr_r}
            if B is not None:
                extra["browser"] = browser_check(lambda D, m=model, c=cols: m.predict_proba(mat(D, c))[:, 1],
                                                 thr_p, thr_r, B)
            record(name, s_oof, p_ev, llr_ev=logit(p_ev), extra=extra)
            if B is not None:
                b = extra["browser"]
                print("      browser: " + "  ".join(
                    f"{k} acc {v['accept']*100:4.0f}% rej {v['reject']*100:4.0f}% (n={v['n']})"
                    for k, v in b.items()))
            best[name] = (kind, hp, cols, model, thr_p)

    # ---- robustness: clean-trained vs multi-condition-trained ------------
    print("\n== robustness (eval subset per condition; enrolment clean) ==")
    rob = {}
    multi = None
    if dev_c:
        multi = {k: np.concatenate([dev[k]] + [dev_c[c][k] for c in dev_c]) for k in ("y", "kind", "speaker")}
        multi["X"] = {c: np.concatenate([dev["X"][c]] + [dev_c[k]["X"][c] for k in dev_c]) for c in dev["X"]}
    for cond in ["clean"] + conds:
        D = ev_c.get(cond) if cond != "clean" else (ev_c["clean"] or ev)
        if D is None:
            continue
        row = {}
        for name, col in (("ECAPA", "cos"), ("AASIST-orig", "lo_orig"), ("AASIST-adapt", "lo_adapt")):
            row[name] = eers(D["X"][col], D)
        row["weakest-link"] = eers(weakest_link(dev, D)[1], D)
        for tag, train in (("clean-trained", dev), ("multi-condition", multi)):
            if train is None:
                continue
            for kind in ("LR", "GB"):
                for fs in ("ecapa+orig+adapt", "ecapa+orig+adapt+quality"):
                    hp = R["systems"][f"{kind} [{fs}]"]["hyperparameters"]
                    cols = FEATURE_SETS[fs]
                    p, _ = fit_predict(kind, hp, mat(train, cols), train["y"], mat(D, cols), train["speaker"])
                    p_tr = oof(kind, hp, mat(train, cols), train["y"], train["speaker"])
                    thr = threshold_at_far(p_tr, train["y"])
                    row[f"{kind} [{fs}] {tag}"] = {**eers(p, D), **op_rates(p, D, thr)}
        rob[cond] = row
        print(f"-- {cond}")
        for k, v in row.items():
            print(f"   {k:52s} SASV {v['SASV_EER']*100:5.2f}%  SV {v['SV_EER']*100:5.2f}%  SPF {v['SPF_EER']*100:5.2f}%"
                  + (f"  | FRR {v['FRR']*100:5.1f}% FAR {v['FAR_all']*100:5.1f}%" if "FRR" in v else ""))
    R["robustness"] = rob
    R["selection_note"] = args.note
    OUT.write_text(json.dumps(R, indent=1, default=float))
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    if args.export:
        export(args.export, R, dev)


if __name__ == "__main__":
    main()
