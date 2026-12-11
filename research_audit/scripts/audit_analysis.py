"""
research_audit/scripts/audit_analysis.py

Single source of every number in research_audit/*.md. Reads only cached,
real model outputs, recomputes the metrics with stated protocols, and writes

    research_audit/results/audit_metrics.json   aggregate metrics (no biometrics)
    research_audit/results/*.csv                table view of every figure
    research_audit/figures/*.pdf|png            figures

    .venv/bin/python research_audit/scripts/audit_analysis.py

Inputs (all produced by code in this repository; none hand-entered):
    results/cache/fusion_dev_clean.npz, fusion_eval_clean.npz   tools/fusion_features.py
    results/cache/audit_captures.npz         research_audit/scripts/score_captures.py
    results/cache/audit_enrol_embeddings.npz research_audit/scripts/enrolment_experiment.py
    results/cache/audit_replay_probe.npz     research_audit/scripts/replay_probe.py
    results/challenge_asr.json               tools/eval_challenge_asr.py
    models/fusion_model.json, models/calibrators_live.json      deployed artefacts
    data/securevoice.db (read-only, aggregate counts only)

Conventions
    lo = log((1 - p) / p): log-odds of BONA FIDE from an AASIST P(spoof).
    Rates carry Wilson 95% intervals. EER intervals are speaker-cluster
    bootstrap percentiles (2,000 resamples, seed 0) unless stated otherwise.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import tools.fusion_experiment as FE  # noqa: E402
from src.assistant.challenge import ChallengeBook, digits_in  # noqa: E402
from src.auth.service import GATE_LLR, REPLAY_COSINE  # noqa: E402
from src.risk.calibration import load_calibrators  # noqa: E402
from src.risk.fusion import FusionModel  # noqa: E402

CACHE = ROOT / "results" / "cache"
OUT = ROOT / "research_audit" / "results"
FIG = ROOT / "research_audit" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
CM = ROOT / "data" / "raw" / "asvspoof2019_la" / "ASVspoof2019_LA_cm_protocols"
Z = 1.959963984540054
B_BOOT = 2000
#: ASVspoof 2019 LA evaluation plan: A16 uses the same algorithm as A04 and
#: A19 the same as A06 (both dev attacks). All other eval attacks are unseen.
KNOWN_EVAL = {"A16": "A04", "A19": "A06"}
DEV_FOLDERS = ("adapt", "shlok")          # L3 calibrator's browser genuine data
M = {}                                    # everything that goes to audit_metrics.json


# ------------------------------------------------------------------ stats --
def wilson(k, n):
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "ci95": [None, None]}
    p = k / n
    den = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / den
    h = Z * np.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / den
    return {"k": int(k), "n": int(n), "rate": float(p), "ci95": [float(max(0, c - h)), float(min(1, c + h))]}


def eer(pos, neg):
    """EER and threshold; higher score = positive class (genuine / bona fide)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    fpr, tpr, thr = roc_curve(y, np.r_[pos, neg])
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i])


def boot_eer(pos, neg, gpos, gneg, n=B_BOOT, seed=0):
    """Speaker-cluster bootstrap: resample groups (speakers) with replacement."""
    rng = np.random.default_rng(seed)
    pos, neg, gpos, gneg = map(np.asarray, (pos, neg, gpos, gneg))
    groups = np.unique(np.r_[gpos, gneg])
    ip = {g: np.flatnonzero(gpos == g) for g in groups}
    ineg = {g: np.flatnonzero(gneg == g) for g in groups}
    vals = []
    for _ in range(n):
        pick = rng.choice(groups, len(groups), replace=True)
        a = np.concatenate([ip[g] for g in pick])
        b = np.concatenate([ineg[g] for g in pick])
        if len(a) and len(b):
            vals.append(eer(pos[a], neg[b])[0])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def boot_rate(flags, groups, n=B_BOOT, seed=0):
    """Cluster bootstrap CI for a rate when items are grouped (sessions)."""
    rng = np.random.default_rng(seed)
    flags, groups = np.asarray(flags, float), np.asarray(groups)
    G = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in G}
    vals = [np.mean(np.concatenate([flags[idx[g]] for g in rng.choice(G, len(G), replace=True)]))
            for _ in range(n)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def mcnemar(a, b):
    """Exact McNemar on paired binary outcomes a, b (same items)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n10, n01 = int(np.sum(a & ~b)), int(np.sum(~a & b))
    p = binomtest(min(n10, n01), n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return {"a_only": n10, "b_only": n01, "both": int(np.sum(a & b)), "neither": int(np.sum(~a & ~b)),
            "p_exact_two_sided": float(p)}


def lo(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log((1 - p) / p)


def dprime(g, i):
    g, i = np.asarray(g), np.asarray(i)
    return float((g.mean() - i.mean()) / np.sqrt((g.var(ddof=1) + i.var(ddof=1)) / 2))


# ------------------------------------------------------------------- data --
def load_asv(name):
    d = np.load(CACHE / f"{name}.npz")
    cols = [str(c) for c in d["cols"]]
    X = {c: d["X"][:, j] for j, c in enumerate(cols)}
    X["lo_orig"], X["lo_adapt"] = lo(X["p_orig"]), lo(X["p_adapt"])
    return {"X": X, "kind": d["kind"].astype(str), "speaker": d["speaker"].astype(str),
            "utt": d["utt"].astype(str), "attack": d["attack"].astype(str),
            "y": (d["kind"] == "target").astype(int)}


def unique_utts(D):
    """One row per utterance (CM-style counting: an utterance is scored once)."""
    _, first = np.unique(D["utt"], return_index=True)
    first = np.sort(first)
    return {k: (v[first] if isinstance(v, np.ndarray) else {c: a[first] for c, a in v.items()})
            for k, v in D.items()}


def true_speaker():
    m = {}
    for split in ("dev", "eval"):
        for line in open(CM / f"ASVspoof2019.LA.cm.{split}.trl.txt"):
            p = line.split()
            m[p[1]] = p[0]
    return m


def ts_of(path):
    m = re.search(r"(\d{8}T\d{6})", path)
    if m:
        return m.group(1)
    return datetime.fromtimestamp(os.path.getmtime(ROOT / path)).strftime("%Y%m%dT%H%M%S")


def load_captures():
    d = np.load(CACHE / "audit_captures.npz")
    n = len(d["path"])
    R = []
    for i in range(n):
        r = {k: d[k][i].item() if hasattr(d[k][i], "item") else d[k][i] for k in d.files if k != "emb"}
        r = {k: (str(v) if isinstance(v, np.str_) else v) for k, v in r.items()}
        r["i"], r["ts"] = i, ts_of(r["path"])
        r["day"] = r["ts"][:8]
        R.append(r)
    return R, d["emb"]


# ---------------------------------------------------------- capture audit --
def capture_inventory(R, E):
    by_sha = defaultdict(list)
    for r in R:
        if r.get("sha"):
            by_sha[r["sha"]].append(r)
    uniq = []
    for s, rs in by_sha.items():
        rs = sorted(rs, key=lambda r: (r["ts"], r["path"]))
        c = dict(rs[0])
        c["copies"] = [r["path"] for r in rs[1:]]
        c["folders"] = sorted({f"{r['user']}/{r['kind']}" for r in rs})
        c["users"] = sorted({r["user"] for r in rs})
        if any(r["user"] == "recordings" and r["kind"] == "live" for r in rs):
            c["set"] = "iphone_finetune"
        elif any(r["kind"] == "playback" for r in rs):
            c["set"] = "playback_browser" if any(r["ext"] == ".webm" and r["kind"] == "playback" for r in rs) \
                else "playback_wav"
        elif c["ext"] == ".webm":
            c["set"] = "live_browser"
        else:
            c["set"] = "other"
        c["label_conflict"] = len({r["kind"] == "playback" for r in rs}) > 1
        c["in_calibration_folders"] = any(r["user"] in DEV_FOLDERS for r in rs)
        c["session"] = f"{c['user']}:{c['day']}"
        uniq.append(c)
    resub = [(c["folders"], len(c["copies"])) for c in uniq if c["copies"]]
    inv = {
        "files_total": len(R),
        "files_by_folder": dict(Counter(f"{r['user']}/{r['kind']}" for r in R)),
        "files_by_ext": dict(Counter(r["ext"] for r in R)),
        "decoded": sum(1 for r in R if r.get("sha")),
        "unusable_files": [r["path"] for r in R if r.get("sha") and not r["usable"]],
        "unique_pcm": len(uniq),
        "duplicate_groups": len(resub),
        "resubmitted_copies": int(sum(k for _, k in resub)),
        "duplicate_groups_detail": [{"folders": f, "extra_copies": k} for f, k in resub],
        "label_conflicts": [c["folders"] for c in uniq if c["label_conflict"]],
        "unique_by_set": dict(Counter(c["set"] for c in uniq if c["usable"])),
        "capture_m4a_all_copies_of_finetune_clips": all(
            any(p.startswith("recordings/live") for p in [c["path"]] + c["copies"])
            for c in uniq if c["ext"] == ".m4a" or any(p.endswith(".m4a") for p in c["copies"])),
        "recording_days_live_browser": sorted({c["day"] for c in uniq if c["set"] == "live_browser" and c["usable"]}),
        "sessions_live_browser": dict(Counter(c["session"] for c in uniq if c["set"] == "live_browser" and c["usable"])),
    }
    # speaker-structure sanity check (embeddings never leave this process)
    live = [c for c in uniq if c["set"] == "live_browser" and c["usable"]]
    groups = sorted({c["user"] for c in live})
    cent = {}
    for g in groups:
        v = E[[c["i"] for c in live if c["user"] == g]].mean(0)
        cent[g] = v / np.linalg.norm(v)
    inv["folder_centroid_cosine"] = {
        g: {h: float(np.mean(E[[c["i"] for c in live if c["user"] == g]] @ cent[h])) for h in groups}
        for g in groups}
    inv["nearest_folder_centroid"] = {
        g: dict(Counter(max(groups, key=lambda h: float(E[c["i"]] @ cent[h])) for c in live if c["user"] == g))
        for g in groups}
    M["capture_inventory"] = inv
    return uniq


# ------------------------------------------------------------ Experiment 1 --
def exp1(dev, ev, uniq, cal3):
    du, eu = unique_utts(dev), unique_utts(ev)
    res = {"note": "rates of 'called synthetic' on genuine speech are FALSE-ALARM rates, not accuracies"}
    thr = {}
    for m in ("orig", "adapt"):
        b, s = du["X"][f"lo_{m}"][du["kind"] != "spoof"], du["X"][f"lo_{m}"][du["kind"] == "spoof"]
        e, t = eer(b, s)
        thr[m] = t
        eb = eu["X"][f"lo_{m}"][eu["kind"] != "spoof"]
        es = eu["X"][f"lo_{m}"][eu["kind"] == "spoof"]
        ee, _ = eer(eb, es)
        res[f"{m}_studio"] = {
            "dev_cm_eer": e, "dev_eer_threshold_lo": t, "dev_n_bona": int(len(b)), "dev_n_spoof": int(len(s)),
            "eval_cm_eer": ee,
            "eval_cm_eer_ci95_speaker_boot": boot_eer(
                eb, es, eu["speaker"][eu["kind"] != "spoof"], eu["speaker"][eu["kind"] == "spoof"]),
            "eval_bona_false_alarm_at_dev_thr": wilson(int(np.sum(eb < t)), len(eb)),
            "eval_spoof_detected_at_dev_thr": wilson(int(np.sum(es < t)), len(es)),
            "eval_bona_false_alarm_at_p05": wilson(int(np.sum(eb < 0)), len(eb)),
            "eval_spoof_detected_at_p05": wilson(int(np.sum(es < 0)), len(es)),
        }
    # S6 gate as a threshold on the adapted model's raw P(spoof)
    a, b_, lp = cal3.slope, cal3.intercept, np.log(cal3.train_prior / (1 - cal3.train_prior))
    res["s6_gate_raw_p_spoof"] = float((GATE_LLR + lp - b_) / a)

    sets = {
        "live_browser_all_unique": [c for c in uniq if c["set"] == "live_browser" and c["usable"]],
        "live_browser_not_in_calibration_folders": [c for c in uniq if c["set"] == "live_browser" and c["usable"]
                                                    and not c["in_calibration_folders"]],
        "live_browser_calibration_folders": [c for c in uniq if c["set"] == "live_browser" and c["usable"]
                                             and c["in_calibration_folders"]],
        "iphone_finetune_clips_IN_TRAINING": [c for c in uniq if c["set"] == "iphone_finetune" and c["usable"]],
        "loudspeaker_playback_browser": [c for c in uniq if c["set"] == "playback_browser" and c["usable"]],
        "loudspeaker_playback_wav": [c for c in uniq if c["set"] == "playback_wav" and c["usable"]],
    }
    res["mic"] = {}
    rows_csv = []
    for name, cs in sets.items():
        po, pn, pa = (np.array([c[k] for c in cs]) for k in ("p_orig", "p_orig_norm", "p_adapt"))
        fo, fa = lo(po) < thr["orig"], lo(pa) < thr["adapt"]
        g6 = cal3.llr(pa) <= GATE_LLR
        r = {
            "n_clips": len(cs), "n_folder_sessions": len({c["session"] for c in cs}),
            "days": sorted({c["day"] for c in cs}),
            "orig_called_synthetic_dev_eer_thr": wilson(int(fo.sum()), len(cs)),
            "adapt_called_synthetic_dev_eer_thr": wilson(int(fa.sum()), len(cs)),
            "orig_called_synthetic_p05": wilson(int(np.sum(po > 0.5)), len(cs)),
            "orig_levelnorm_called_synthetic_p05": wilson(int(np.sum(pn > 0.5)), len(cs)),
            "adapt_called_synthetic_p05": wilson(int(np.sum(pa > 0.5)), len(cs)),
            "s6_gate_fired": wilson(int(g6.sum()), len(cs)),
            "median_lo_orig": float(np.median(lo(po))) if len(cs) else None,
            "median_lo_orig_levelnorm": float(np.median(lo(pn))) if len(cs) else None,
            "median_lo_adapt": float(np.median(lo(pa))) if len(cs) else None,
        }
        if len(cs) > 1:
            r["paired_mcnemar_orig_vs_adapt_dev_thr"] = mcnemar(fo, fa)
            r["paired_mcnemar_orig_vs_origlevelnorm_p05"] = mcnemar(po > 0.5, pn > 0.5)
            sess = [c["session"] for c in cs]
            if len(set(sess)) > 2:
                r["orig_dev_thr_session_bootstrap_ci95"] = boot_rate(fo, sess)
                r["adapt_dev_thr_session_bootstrap_ci95"] = boot_rate(fa, sess)
        res["mic"][name] = r
        for c in cs:
            rows_csv.append([name, c["session"], round(float(lo(c["p_orig"])), 4),
                             round(float(lo(c["p_orig_norm"])), 4), round(float(lo(c["p_adapt"])), 4)])
    # speaker-familiarity check: the adapted model was fine-tuned on iPhone clips
    # attributed to the main speaker, whose folders (adapt, shlok) dominate the
    # genuine set. Compare false alarms in those folders vs the other folders.
    from scipy.stats import fisher_exact
    a_in, a_out = sets["live_browser_calibration_folders"], sets["live_browser_not_in_calibration_folders"]
    fam = {}
    for m in ("orig", "adapt"):
        k_in = int(np.sum(lo([c[f"p_{m}"] for c in a_in]) < thr[m]))
        k_out = int(np.sum(lo([c[f"p_{m}"] for c in a_out]) < thr[m]))
        fam[m] = {"main_speaker_folders": wilson(k_in, len(a_in)), "other_folders": wilson(k_out, len(a_out)),
                  "fisher_p_two_sided": float(fisher_exact([[k_in, len(a_in) - k_in],
                                                            [k_out, len(a_out) - k_out]])[1])}
    res["speaker_familiarity_check"] = fam
    # per recording day (sessions are correlated: report the spread)
    res["live_browser_by_day"] = {}
    for day in sorted({c["day"] for c in sets["live_browser_all_unique"]}):
        cs = [c for c in sets["live_browser_all_unique"] if c["day"] == day]
        res["live_browser_by_day"][day] = {
            "n": len(cs),
            "orig": wilson(int(np.sum(lo([c["p_orig"] for c in cs]) < thr["orig"])), len(cs)),
            "adapt": wilson(int(np.sum(lo([c["p_adapt"] for c in cs]) < thr["adapt"])), len(cs))}
    with open(OUT / "exp1_mic_scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "session", "lo_orig", "lo_orig_levelnorm", "lo_adapt"])
        w.writerows(rows_csv)
    M["exp1_aasist_domain"] = res
    return thr, sets


# ------------------------------------------------------------ Experiment 2 --
def exp2(dev, ev, sets, cal3):
    res = {"gate_llr": GATE_LLR, "gate_origin": "fixed a priori at 10:1 odds (ln 10 = 2.30); "
           "the score-to-LLR map was fitted on dev data (tools/fit_live_calibrators.py)",
           "calibrator_training_n": cal3.n_train}
    g = lambda p: cal3.llr(np.asarray(p, float)) <= GATE_LLR  # noqa: E731
    du, eu = unique_utts(dev), unique_utts(ev)
    pa = lambda D: 1 / (1 + np.exp(D["X"]["lo_adapt"]))  # noqa: E731
    res["genuine_false_alarm"] = {
        "asvspoof_dev_bona_IN_PARTITION_OF_CALIBRATOR": wilson(int(g(pa(du))[du["kind"] != "spoof"].sum()),
                                                                int(np.sum(du["kind"] != "spoof"))),
        "asvspoof_eval_bona_HELD_OUT": wilson(int(g(pa(eu))[eu["kind"] != "spoof"].sum()),
                                              int(np.sum(eu["kind"] != "spoof"))),
        "mic_calibration_folders_IN_SAMPLE": sets["live_browser_calibration_folders"],
        "mic_other_folders_USED_FOR_DESIGN_CHOICES": sets["live_browser_not_in_calibration_folders"],
    }
    for k in ("mic_calibration_folders_IN_SAMPLE", "mic_other_folders_USED_FOR_DESIGN_CHOICES"):
        cs = res["genuine_false_alarm"][k]
        res["genuine_false_alarm"][k] = wilson(int(g([c["p_adapt"] for c in cs]).sum()), len(cs))
    res["detection_by_attack"] = {}
    rows = []
    for split, D in (("dev", du), ("eval", eu)):
        for a in sorted(set(D["attack"][D["kind"] == "spoof"])):
            m = D["attack"] == a
            r = wilson(int(g(pa(D))[m].sum()), int(m.sum()))
            r["split"] = split
            r["same_algorithm_as_dev"] = KNOWN_EVAL.get(a)
            res["detection_by_attack"][a] = r
            rows.append([split, a, r["k"], r["n"], r["rate"], *r["ci95"], KNOWN_EVAL.get(a, "")])
    sp_dev, sp_ev = du["kind"] == "spoof", eu["kind"] == "spoof"
    unseen = sp_ev & ~np.isin(eu["attack"], list(KNOWN_EVAL))
    res["detection_overall"] = {
        "dev_A01_A06_IN_PARTITION": wilson(int(g(pa(du))[sp_dev].sum()), int(sp_dev.sum())),
        "eval_A07_A19_all": wilson(int(g(pa(eu))[sp_ev].sum()), int(sp_ev.sum())),
        "eval_unseen_algorithms_only": wilson(int(g(pa(eu))[unseen].sum()), int(unseen.sum())),
    }
    # sensitivity of the gate constant (exploratory; -2.3 was NOT chosen from this)
    grid = np.round(np.arange(-6.0, 0.01, 0.1), 2)
    llr_eb = cal3.llr(pa(eu)[~sp_ev]); llr_es = cal3.llr(pa(eu)[sp_ev])
    mic = np.array([c["p_adapt"] for c in sets["live_browser_all_unique"]])
    llr_mic = cal3.llr(mic)
    sens = [[float(t), float(np.mean(llr_eb <= t)), float(np.mean(llr_es <= t)), float(np.mean(llr_mic <= t))]
            for t in grid]
    res["sensitivity_note"] = "exploratory; computed on eval/mic, so it must not be used to re-select the gate"
    M["exp2_s6_gate"] = res
    with open(OUT / "exp2_s6_by_attack.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "attack", "detected", "n", "rate", "ci_lo", "ci_hi", "same_algorithm_as"])
        w.writerows(rows)
    with open(OUT / "exp2_gate_sensitivity.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gate_llr", "eval_bona_false_alarm", "eval_spoof_detection", "mic_genuine_false_alarm"])
        w.writerows(sens)
    return sens


# ------------------------------------------------------------ Experiment 3 --
def exp3(ev, uniq, Ecap):
    p = CACHE / "audit_enrol_embeddings.npz"
    if not p.exists():
        M["exp3_enrolment"] = {"status": "not run"}
        return None
    d = np.load(p)
    emb = {str(u): e for u, e in zip(d["utt"], d["emb"])}
    speech = {str(u): float(s) for u, s in zip(d["utt"], d["speech_s"])}
    pools = {str(s): str(l).split(",") for s, l in zip(d["enrol_spk"], d["enrol_lists"])}
    bona = np.isin(ev["kind"], ["target", "nontarget"])
    T = {"spk": ev["speaker"][bona], "utt": ev["utt"][bona], "y": ev["y"][bona]}
    Tu = np.array([emb[u] for u in T["utt"]])
    rng = np.random.default_rng(0)
    R_DRAWS = 30
    res = {"protocol": "ASVspoof 2019 LA eval, bona fide only; 48 speakers; official enrolment pools "
           "(11 or 19 utts); 600 target + 600 non-target trials from fusion_eval_clean.npz; "
           f"{R_DRAWS} random enrolment draws per N", "by_n": {}}
    draws_tab = []
    for N in (1, 2, 3, 5, 8, 11):
        eers_, dps, gmed, imed, gotS, sec = [], [], [], [], [], []
        last = None
        for r in range(R_DRAWS):
            cent, tot = {}, {}
            for s, pool in pools.items():
                pick = list(rng.choice(pool, N, replace=False))
                v = np.mean([emb[u] for u in pick], 0)
                cent[s] = v / np.linalg.norm(v)
                tot[s] = sum(speech[u] for u in pick)
            cos = np.einsum("ij,ij->i", Tu, np.array([cent[s] for s in T["spk"]]))
            gpos, gneg = cos[T["y"] == 1], cos[T["y"] == 0]
            eers_.append(eer(gpos, gneg)[0]); dps.append(dprime(gpos, gneg))
            gmed.append(float(np.median(gpos))); imed.append(float(np.median(gneg)))
            sec.append(float(np.mean(list(tot.values()))))
            draws_tab += [[N, r, s, tot[s]] for s in tot]
            last = (cos, tot)
            if r == 0:
                ci = boot_eer(gpos, gneg, T["spk"][T["y"] == 1], T["spk"][T["y"] == 0])
        res["by_n"][str(N)] = {
            "eer_mean": float(np.mean(eers_)), "eer_draw_range_2.5_97.5": [float(np.percentile(eers_, 2.5)),
                                                                          float(np.percentile(eers_, 97.5))],
            "eer_draw0_speaker_boot_ci95": ci, "dprime_mean": float(np.mean(dps)),
            "genuine_cos_median": float(np.mean(gmed)), "impostor_cos_median": float(np.mean(imed)),
            "mean_enrolment_speech_s": float(np.mean(sec))}
    # count vs duration: at fixed N, split draws by total enrolment speech per speaker
    split = {}
    for N in (2, 3, 5):
        lo_e, hi_e = [], []
        for r in range(R_DRAWS):
            cent, tot = {}, {}
            for s, pool in pools.items():
                pick = list(rng.choice(pool, N, replace=False))
                v = np.mean([emb[u] for u in pick], 0)
                cent[s] = v / np.linalg.norm(v); tot[s] = sum(speech[u] for u in pick)
            med = np.median(list(tot.values()))
            cos = np.einsum("ij,ij->i", Tu, np.array([cent[s] for s in T["spk"]]))
            for bucket, sel in (("short", [s for s in tot if tot[s] <= med]), ("long", [s for s in tot if tot[s] > med])):
                m = np.isin(T["spk"], sel)
                e_ = eer(cos[m & (T["y"] == 1)], cos[m & (T["y"] == 0)])[0]
                (lo_e if bucket == "short" else hi_e).append(e_)
        split[str(N)] = {"eer_shorter_half_of_speakers": float(np.mean(lo_e)),
                         "eer_longer_half_of_speakers": float(np.mean(hi_e)),
                         "caveat": "halves contain different speakers; speaker difficulty confounds duration"}
    res["fixed_n_duration_split"] = split
    # within-speaker paired contrast: same speaker, same N, shorter vs longer draws
    pair = []
    for N in (1, 3):
        diffs = []
        for s, pool in pools.items():
            m = T["spk"] == s
            if not ((T["y"][m] == 1).any() and (T["y"][m] == 0).any()):
                continue
            cands = []
            for _ in range(40):
                pick = list(rng.choice(pool, N, replace=False))
                v = np.mean([emb[u] for u in pick], 0); v /= np.linalg.norm(v)
                c = Tu[m] @ v
                sep = c[T["y"][m] == 1].mean() - c[T["y"][m] == 0].mean()
                cands.append((sum(speech[u] for u in pick), sep))
            cands.sort()
            k = len(cands) // 3
            diffs.append(np.mean([x[1] for x in cands[-k:]]) - np.mean([x[1] for x in cands[:k]]))
        diffs = np.array(diffs)
        pair.append({"N": N, "n_speakers": int(len(diffs)),
                     "mean_separation_gain_long_minus_short_tertile": float(diffs.mean()),
                     "speakers_with_gain": int(np.sum(diffs > 0)),
                     "sign_test_p": float(binomtest(int(np.sum(diffs > 0)), len(diffs), 0.5).pvalue)})
    res["within_speaker_duration_contrast"] = pair
    # browser genuine-only replication of the old 0.51 -> 0.69 statement
    own = [c for c in uniq if c["set"] == "live_browser" and c["usable"] and c["user"] == "adapt"]
    oth = [c for c in uniq if c["set"] == "live_browser" and c["usable"] and c["user"] in ("atharva", "damo")]
    bro = {}
    for N in (1, 3, 5, 8):
        g, im = [], []
        for r in range(200):
            idx = rng.permutation(len(own))
            en, te = idx[:N], idx[N:]
            v = Ecap[[own[j]["i"] for j in en]].mean(0); v /= np.linalg.norm(v)
            g.append(float(np.median(Ecap[[own[j]["i"] for j in te]] @ v)))
            im.append(float(np.median(Ecap[[c["i"] for c in oth]] @ v)))
        bro[str(N)] = {"genuine_cos_median": float(np.mean(g)), "other_folder_cos_median": float(np.mean(im))}
    res["browser_genuine_only"] = {"n_owner_clips": len(own), "n_other_folder_clips": len(oth), "by_n": bro,
                                   "caveat": "one speaker; other-folder labels unreliable; exploratory"}
    M["exp3_enrolment"] = res
    with open(OUT / "exp3_enrolment.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N", "eer_mean", "draw_lo", "draw_hi", "boot_lo", "boot_hi", "dprime", "gen_cos_med",
                    "imp_cos_med", "enrol_speech_s"])
        for N, v in res["by_n"].items():
            w.writerow([N, v["eer_mean"], *v["eer_draw_range_2.5_97.5"], *v["eer_draw0_speaker_boot_ci95"],
                        v["dprime_mean"], v["genuine_cos_median"], v["impostor_cos_median"],
                        v["mean_enrolment_speech_s"]])
    return res


# ------------------------------------------------------------ Experiment 4 --
def exp4(uniq, Ecap, R):
    res = {}
    res["exact_resubmissions"] = {
        "duplicate_groups": M["capture_inventory"]["duplicate_groups"],
        "resubmitted_copies": M["capture_inventory"]["resubmitted_copies"],
        "detected_by_pcm_fingerprint": "all, by construction (identical SHA-256 of decoded PCM)",
        "note": "file copies are not acoustic replays; this shows the check works, not replay robustness"}
    live = [c for c in uniq if c["usable"] and c["set"] in ("live_browser", "iphone_finetune")]
    E = Ecap[[c["i"] for c in live]]
    S = E @ E.T
    iu = np.triu_indices(len(live), 1)
    d = S[iu]
    res["distinct_genuine_pairs"] = {
        "n_pairs": int(len(d)), "max_cosine": float(d.max()),
        "pairs_at_or_above_replay_cosine": int(np.sum(d >= REPLAY_COSINE)), "replay_cosine": REPLAY_COSINE,
        "p99_cosine": float(np.percentile(d, 99))}
    # loudspeaker playbacks against their most similar live clip, and against
    # the live clip recorded immediately before them (the probable source)
    pb = [c for c in uniq if c["usable"] and c["set"] in ("playback_browser", "playback_wav")]
    allrec = [r for r in R if r.get("sha") and r["usable"] and r["kind"] != "playback"]
    rows = []
    for c in pb:
        e = Ecap[c["i"]]
        # a byte-identical copy of the playback file itself is not its source
        sims = [(float(e @ Ecap[r["i"]]), r) for r in allrec if r["sha"] != c["sha"]]
        best = max(sims, key=lambda t: t[0])
        prev = [r for r in allrec if r["ts"] < c["ts"] and r["user"] in (c["user"], "recordings")
                and r["sha"] != c["sha"]]
        src = max(prev, key=lambda r: r["ts"]) if prev else None
        rows.append({"set": c["set"], "max_cos_any_live": best[0],
                     "cos_prev_live": float(e @ Ecap[src["i"]]) if src else None})
    mx = np.array([r["max_cos_any_live"] for r in rows])
    res["loudspeaker_playback"] = {
        "n": len(rows), "by_set": dict(Counter(r["set"] for r in rows)),
        "max_cos_to_any_genuine_median": float(np.median(mx)), "max_cos_to_any_genuine_max": float(mx.max()),
        "caught_by_embedding_rule": wilson(int(np.sum(mx >= REPLAY_COSINE)), len(rows)),
        "cos_to_preceding_genuine_clip_median": float(np.median(
            [r["cos_prev_live"] for r in rows if r["cos_prev_live"] is not None])),
        "label_conflict_note": "one adapt/playback file is byte-identical to a later shlok/authorize "
                               "upload; compared against its own copy it would trivially score 1.0",
        "caught_by_pcm_fingerprint": "0 by construction unless the identical file is re-submitted"}
    # deployed fusion and S6 on the browser playbacks vs the owner template
    p = CACHE / "audit_replay_probe.npz"
    if p.exists():
        q = np.load(p)
        sha_of = {r["path"]: r.get("sha") for r in R}
        ok_sha = {c["sha"] for c in uniq if c["usable"] and c["set"] == "live_browser"}
        keep = np.array([sha_of.get(str(x)) in ok_sha for x in q["path"]])
        res["digital_edit_probe"] = {"note": "probe rows restricted to the canonical unique genuine set",
                                     "clips": int(len({str(x) for x in q["path"][keep]}))}
        for t in sorted(set(q["transform"].astype(str))):
            m = (q["transform"] == t) & keep
            c = q["cos"][m]
            res["digital_edit_probe"][t] = {
                "n": int(m.sum()), "pcm_fingerprint_still_matches": wilson(int(q["sha_match"][m].sum()), int(m.sum())),
                "embedding_rule_catches": wilson(int(np.sum(c >= REPLAY_COSINE)), int(m.sum())),
                "cos_median": float(np.median(c)), "cos_min": float(c.min())}
    M["exp4_replay"] = res
    return rows


# ------------------------------------------------------- Experiment 5 / 6 --
def deployed_scores(model, D):
    return np.array([model.llr({c: float(D["X"][c][i]) for c in model.features}) for i in range(len(D["y"]))])


def exp5(ev, model, cal3):
    res = {}
    R = json.load(open(ROOT / "results" / "challenge_asr.json"))
    for cfg, v in R.items():
        rows = v["rows"]
        strings = sorted({r["said"] for r in rows})
        out = {"n_clips": len(rows), "n_voices": len({r["voice"] for r in rows}),
               "n_digit_strings": len(strings), "conditions": sorted({r["cond"] for r in rows})}
        acc, exact, empty, S_, D_, I_, N_ = [], [], [], 0, 0, 0, 0
        fa_k = fa_n = 0
        per = defaultdict(list)
        for r in rows:
            h = digits_in(r["heard"])
            ok = ChallengeBook.check(r["said"], r["heard"]).matched
            acc.append(ok); exact.append(h == r["said"]); empty.append(h == "")
            s, d_, i_ = edit_ops(r["said"], h)
            S_ += s; D_ += d_; I_ += i_; N_ += len(r["said"])
            per[(r["voice"], r["cond"])].append(ok)
            for w in strings:
                if w != r["said"]:
                    fa_n += 1
                    fa_k += ChallengeBook.check(w, r["heard"]).matched
        out.update({
            "accepted_by_deployed_rule": wilson(int(sum(acc)), len(acc)),
            "exact_digit_sequence": wilson(int(sum(exact)), len(exact)),
            "no_digits_transcribed": wilson(int(sum(empty)), len(empty)),
            "digit_error_rate": (S_ + D_ + I_) / N_, "substitutions": S_, "deletions": D_, "insertions": I_,
            "n_digits": N_,
            "per_digit_accuracy": 1 - (S_ + D_) / N_,
            "wrong_string_accepted_all_pairs": wilson(int(fa_k), int(fa_n)),
            "by_voice_condition": {f"{a}|{b}": wilson(int(sum(x)), len(x)) for (a, b), x in sorted(per.items())},
            "stored_pass_rates_match_recomputed": None})
        for cond in ("clean", "noise15"):
            rec = np.mean([ChallengeBook.check(r["said"], r["heard"]).matched for r in rows if r["cond"] == cond])
            out[f"recomputed_pass_{cond}"] = float(rec)
            out[f"stored_pass_{cond}"] = v[cond]["pass_rate"]
        res[cfg] = out
    res["caveat"] = "macOS TTS voices, not people; no live genuine-user challenge data of useful size"
    # live operational log (mixed model versions; anecdotal)
    con = sqlite3.connect(f"file:{ROOT / 'data' / 'securevoice.db'}?mode=ro", uri=True)
    res["live_db_attempts"] = {f"{k} {v}": n for (k, v), n in Counter(
        con.execute("select kind, verdict from auth_attempts").fetchall()).items()}
    pm = [r[0] for r in con.execute("select processing_ms from auth_attempts where processing_ms is not null")]
    res["live_db_processing_ms"] = {"n": len(pm), "median": float(np.median(pm)) if pm else None,
                                    "p90": float(np.percentile(pm, 90)) if pm else None}
    res["live_db_security_events"] = dict(Counter(r[0] for r in con.execute("select event_type from security_events")))
    con.close()

    # does averaging two utterances help speaker verification? (deployed fused LLR, eval)
    spk_of = true_speaker()
    f = deployed_scores(model, ev)
    groups = defaultdict(list)
    for i, (k, s, a, u) in enumerate(zip(ev["kind"], ev["speaker"], ev["attack"], ev["utt"])):
        src = spk_of.get(u, "?") if k == "nontarget" else (a if k == "spoof" else s)
        groups[(k, s, src)].append(i)
    one = {"target": [], "nontarget": [], "spoof": []}
    two = {"target": [], "nontarget": [], "spoof": []}
    grp1 = {k: [] for k in one}; grp2 = {k: [] for k in one}
    for (k, s, src), idx in groups.items():
        for i in idx:
            one[k].append(f[i]); grp1[k].append(s)
        for x in range(len(idx)):
            for y in range(x + 1, len(idx)):
                two[k].append((f[idx[x]] + f[idx[y]]) / 2); grp2[k].append(s)
    comb = {}
    for label, A, G in (("single", one, grp1), ("mean_of_two_same_source", two, grp2)):
        comb[label] = {}
        for neg in ("nontarget", "spoof"):
            comb[label][f"target_vs_{neg}_eer"] = eer(A["target"], A[neg])[0]
            comb[label][f"target_vs_{neg}_ci95"] = boot_eer(A["target"], A[neg], G["target"], G[neg], n=500)
            comb[label][f"n_{neg}"] = len(A[neg])
        comb[label]["n_target"] = len(A["target"])
    comb["caveat"] = ("pairs reuse utterances, so pair counts are not independent samples; CIs resample "
                      "claimed speakers. Same-source pairs only exist where a group has >= 2 trials.")
    res["utterance_averaging_eval"] = comb
    M["exp5_challenge"] = res


def edit_ops(ref, hyp):
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), int)
    D[:, 0], D[0, :] = range(n + 1), range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, S, Dl, I = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            S += ref[i - 1] != hyp[j - 1]; i -= 1; j -= 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            Dl += 1; i -= 1
        else:
            I += 1; j -= 1
    return S, Dl, I


def exp6(dev, ev, uniq, Ecap, model, cal3):
    res = {"deployed": json.loads((ROOT / "models" / "fusion_model.json").read_text())}
    res["deployed"] = {k: v for k, v in res["deployed"].items() if k in (
        "type", "features", "coef", "intercept", "hyperparameters", "tau_accept_llr", "tau_reject_llr",
        "train_prior", "ecapa_only_cos_threshold")}
    y_dev = dev["y"]
    res["class_balance"] = {s: dict(Counter(D["kind"])) for s, D in (("dev", dev), ("eval", ev))}
    res["n_speakers"] = {"dev": int(len(set(dev["speaker"]))), "eval": int(len(set(ev["speaker"])))}
    systems, mic_dec = {}, {}
    # owner template for the microphone check (first 3 `adapt/live` clips, as the tools do)
    own_live = sorted([c for c in uniq if c["usable"] and c["set"] == "live_browser" and c["path"].startswith(
        "data/captures/adapt/live")], key=lambda c: c["ts"])[:3]
    tmpl = Ecap[[c["i"] for c in own_live]].mean(0); tmpl /= np.linalg.norm(tmpl)
    mic_gen = [c for c in uniq if c["usable"] and c["set"] == "live_browser" and c["user"] == "adapt"
               and c not in own_live]
    mic_pb = [c for c in uniq if c["usable"] and c["set"] == "playback_browser"]

    def micX(cs, cols):
        X = {"cos": np.array([float(Ecap[c["i"]] @ tmpl) for c in cs]),
             "lo_orig": lo([c["p_orig"] for c in cs]), "lo_adapt": lo([c["p_adapt"] for c in cs])}
        return np.column_stack([X[c] for c in cols]), X

    def add(name, s_dev, s_ev, mic=None):
        thr = FE.threshold_at_far(s_dev, y_dev)
        t, n, s = (ev["kind"] == k for k in ("target", "nontarget", "spoof"))
        r = {"SASV_EER": eer(s_ev[t], s_ev[n | s])[0],
             "SASV_EER_ci95": boot_eer(s_ev[t], s_ev[n | s], ev["speaker"][t], ev["speaker"][n | s], n=1000),
             "SV_EER": eer(s_ev[t], s_ev[n])[0], "SPF_EER": eer(s_ev[t], s_ev[s])[0],
             "dev_far1pct_threshold": thr,
             "eval_FRR": wilson(int(np.sum(s_ev[t] < thr)), int(t.sum())),
             "eval_FAR_nontarget": wilson(int(np.sum(s_ev[n] >= thr)), int(n.sum())),
             "eval_FAR_spoof": wilson(int(np.sum(s_ev[s] >= thr)), int(s.sum()))}
        if mic is not None:
            g, pbk = mic
            r["mic_owner_genuine_accepted"] = wilson(int(np.sum(g >= thr)), len(g))
            r["mic_loudspeaker_playback_accepted"] = wilson(int(np.sum(pbk >= thr)), len(pbk))
            mic_dec[name] = (g >= thr, pbk >= thr)
        systems[name] = r
        return thr

    gX, _ = micX(mic_gen, ["cos"]); pX, _ = micX(mic_pb, ["cos"])
    add("ECAPA cosine alone", dev["X"]["cos"], ev["X"]["cos"], (gX[:, 0], pX[:, 0]))
    for fs in ("ecapa+orig", "ecapa+adapt", "ecapa+orig+adapt"):
        cols = FE.FEATURE_SETS[fs]
        Dd = {"X": dev["X"]}
        Xd = np.column_stack([dev["X"][c] for c in cols]); Xe = np.column_stack([ev["X"][c] for c in cols])
        cv = []
        for hp in FE.GRIDS["LR"]:
            s = FE.logit(FE.oof("LR", hp, Xd, y_dev, dev["speaker"]))
            cv.append((eer(s[y_dev == 1], s[y_dev == 0])[0], hp["C"], s))
        _, C, s_oof = min(cv, key=lambda t: t[0])
        p_ev, m = FE.fit_predict("LR", {"C": C}, Xd, y_dev, Xe, dev["speaker"])
        g_, _ = micX(mic_gen, cols); pb_, _ = micX(mic_pb, cols)
        mic = (FE.logit(np.clip(m.predict_proba(g_)[:, 1], 1e-6, 1 - 1e-6)),
               FE.logit(np.clip(m.predict_proba(pb_)[:, 1], 1e-6, 1 - 1e-6)))
        add(f"LR [{fs}] (refit, C={C})", s_oof, FE.logit(p_ev), mic)
        if fs == "ecapa+orig+adapt":
            s_three = FE.logit(p_ev)
    # the deployed artefact itself, scored exactly as the app does
    f_ev = deployed_scores(model, ev)
    t, n, s = (ev["kind"] == k for k in ("target", "nontarget", "spoof"))
    acc, rej = model.thresholds.tau_allow, model.thresholds.tau_deny
    g6 = cal3.llr(1 / (1 + np.exp(ev["X"]["lo_adapt"]))) <= GATE_LLR
    single = {}
    for k, msk in (("target", t), ("nontarget", n), ("spoof", s)):
        nn = int(msk.sum())
        single[k] = {"n": nn,
                     "stopped_S6": wilson(int(np.sum(g6[msk])), nn),
                     "accept": wilson(int(np.sum(~g6[msk] & (f_ev[msk] >= acc))), nn),
                     "reject": wilson(int(np.sum(~g6[msk] & (f_ev[msk] < rej))), nn),
                     "uncertain_band": wilson(int(np.sum(~g6[msk] & (f_ev[msk] >= rej) & (f_ev[msk] < acc))), nn)}
    _, Xg = micX(mic_gen, model.features)
    fm = np.array([model.llr({c: float(Xg[c][i]) for c in model.features}) for i in range(len(mic_gen))])
    _, Xp = micX(mic_pb, model.features)
    fp = np.array([model.llr({c: float(Xp[c][i]) for c in model.features}) for i in range(len(mic_pb))])
    g6m = cal3.llr(np.array([c["p_adapt"] for c in mic_gen])) <= GATE_LLR
    g6p = cal3.llr(np.array([c["p_adapt"] for c in mic_pb])) <= GATE_LLR
    for k, ff, gg in (("mic_owner_genuine", fm, g6m), ("mic_loudspeaker_playback", fp, g6p)):
        nn = len(ff)
        single[k] = {"n": nn, "stopped_S6": wilson(int(gg.sum()), nn),
                     "accept": wilson(int(np.sum(~gg & (ff >= acc))), nn),
                     "reject": wilson(int(np.sum(~gg & (ff < rej))), nn),
                     "uncertain_band": wilson(int(np.sum(~gg & (ff >= rej) & (ff < acc))), nn)}
    res["deployed_artifact_eval"] = {
        "SASV_EER": eer(f_ev[t], f_ev[n | s])[0], "SV_EER": eer(f_ev[t], f_ev[n])[0],
        "SPF_EER": eer(f_ev[t], f_ev[s])[0], "accept_llr": acc, "reject_llr": rej,
        "single_utterance_policy": single,
        "mic_template": [c["path"] for c in own_live], "mic_n_genuine": len(mic_gen)}
    res["systems_refit"] = systems
    ref = next(k for k in mic_dec if k.startswith("LR [ecapa+adapt]"))
    res["paired_mic_vs_deployed"] = {
        k: {"genuine_accepted_mcnemar(other, deployed)": mcnemar(v[0], mic_dec[ref][0]),
            "playback_accepted_mcnemar(other, deployed)": mcnemar(v[1], mic_dec[ref][1])}
        for k, v in mic_dec.items() if k != ref}
    stored = json.load(open(ROOT / "results" / "fusion_experiment.json"))["systems"]
    res["stored_vs_refit_SASV_EER"] = {
        k: stored[k]["SASV_EER"] for k in ("ECAPA cosine alone", "LR [ecapa+orig]", "LR [ecapa+adapt]",
                                           "LR [ecapa+orig+adapt]") if k in stored}
    M["exp6_fusion"] = res
    # DET data for the figure
    det = {}
    for name, sc in (("ECAPA cosine alone", ev["X"]["cos"]), ("Deployed LR [ECAPA + adapted]", f_ev),
                     ("LR [ECAPA + original + adapted]", s_three)):
        det[name] = (sc[t], sc[n | s])
    return det, (fm, fp)


# ---------------------------------------------------------------- latency --
def latency(R):
    rs = [r for r in R if r.get("sha") and r["usable"]]
    dur = np.array([r["duration_s"] for r in rs])
    out = {"hardware": "this MacBook (Apple silicon, CPU, torch 2 threads), app idle in background",
           "n_clips": len(rs), "duration_s_median": float(np.median(dur))}
    for k, lab in (("ms_embed", "ECAPA"), ("ms_adapt", "AASIST adapted"), ("ms_orig", "AASIST original")):
        v = np.array([r[k] for r in rs])
        slope, icpt = np.polyfit(dur, v, 1)
        out[lab] = {"median_ms": float(np.median(v)), "p90_ms": float(np.percentile(v, 90)),
                    "ms_per_audio_second": float(slope), "intercept_ms": float(icpt)}
    M["latency"] = out
    with open(OUT / "latency.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["duration_s", "ms_ecapa", "ms_aasist_adapted", "ms_aasist_original"])
        w.writerows([[r["duration_s"], r["ms_embed"], r["ms_adapt"], r["ms_orig"]] for r in rs])
    return rs


# ---------------------------------------------------------------- figures --
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.5, "axes.axisbelow": True, "axes.spines.top": False,
        "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
        "savefig.facecolor": SURF, "pdf.fonttype": 42, "lines.linewidth": 1.5, "legend.frameon": False})
    return plt


def err(r):
    """Asymmetric error bar (%) from a wilson() dict, clamped at 0."""
    return [[max(0.0, (r["rate"] - r["ci95"][0]) * 100)], [max(0.0, (r["ci95"][1] - r["rate"]) * 100)]]


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")


def figures(thr, sets, sens, det, mic_fused):
    plt = style()
    e1 = M["exp1_aasist_domain"]

    # F1: false alarms on genuine microphone speech vs studio behaviour
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    rows = [("All unique\nbrowser clips", "live_browser_all_unique"),
            ("Folders not used\nfor calibration", "live_browser_not_in_calibration_folders")]
    series = [("Original AASIST-L", "orig_called_synthetic_dev_eer_thr", C1, "o"),
              ("Adapted AASIST-L", "adapt_called_synthetic_dev_eer_thr", C2, "s"),
              ("S6 gate (adapted, 10:1)", "s6_gate_fired", C3, "^")]
    for j, (lab, key, col, mk) in enumerate(series):
        for i, (_, sk) in enumerate(rows):
            r = e1["mic"][sk][key]
            yv = i + (j - 1) * 0.22
            ax.errorbar(r["rate"] * 100, yv, xerr=err(r),
                        fmt=mk, color=col, ms=5, capsize=0, elinewidth=1.2, label=lab if i == 0 else None)
            ax.text(r["ci95"][1] * 100 + 1.5, yv, f"{r['k']}/{r['n']}", va="center", fontsize=6.5, color=INK2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Genuine clips called synthetic (%) [95% Wilson CI]")
    ax.set_title("(a) Live microphone speech: false alarms", loc="left")
    ax.legend(loc="lower right", handletextpad=0.3)
    ax = axes[1]
    labs = ["Studio bona fide\nfalse alarm", "Studio spoof\ndetected"]
    for j, (m, lab, col, mk) in enumerate((("orig", "Original", C1, "o"), ("adapt", "Adapted", C2, "s"))):
        st = e1[f"{m}_studio"]
        for i, k in enumerate(("eval_bona_false_alarm_at_dev_thr", "eval_spoof_detected_at_dev_thr")):
            r = st[k]
            yv = i + (j - 0.5) * 0.25
            ax.errorbar(r["rate"] * 100, yv, xerr=err(r),
                        fmt=mk, color=col, ms=5, elinewidth=1.2, label=lab if i == 0 else None)
    ax.set_yticks(range(2), labs)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Rate (%) on ASVspoof 2019 LA eval")
    ax.set_title("(b) Studio audio, same thresholds", loc="left")
    ax.legend(loc="center right")
    fig.tight_layout()
    save(fig, "fig_aasist_domain_shift")
    plt.close(fig)

    # F2: score distributions -- domain shift made visible
    du = unique_utts(load_asv("fusion_eval_clean"))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    mic = sets["live_browser_all_unique"]
    bins = np.linspace(-12, 12, 49)
    for ax, m, title in ((axes[0], "orig", "(a) Original AASIST-L"), (axes[1], "adapt", "(b) Adapted AASIST-L")):
        bona = du["X"][f"lo_{m}"][du["kind"] != "spoof"]; spoof = du["X"][f"lo_{m}"][du["kind"] == "spoof"]
        micv = lo([c[f"p_{m}"] for c in mic])
        for v, lab, col in ((bona, f"Studio bona fide (n={len(bona)})", C1),
                            (spoof, f"Studio spoof A07-A19 (n={len(spoof)})", C2),
                            (micv, f"Browser mic, genuine (n={len(micv)})", C3)):
            ax.hist(np.clip(v, -12, 12), bins=bins, density=True, histtype="step", color=col, lw=1.6, label=lab)
        ax.axvline(thr[m], color=INK2, lw=1)
        ax.text(thr[m] + 0.3, ax.get_ylim()[1] * 0.92 if ax.get_ylim()[1] > 0 else 0.3, "dev EER\nthreshold",
                fontsize=6.5, color=INK2, va="top")
        ax.set_title(title, loc="left")
        ax.set_xlabel("log-odds bona fide  (left = 'synthetic')")
    axes[0].set_ylabel("Density")
    axes[1].legend(loc="upper left", fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig_aasist_score_distributions")
    plt.close(fig)

    # F3: S6 detection per attack
    e2 = M["exp2_s6_gate"]
    atk = e2["detection_by_attack"]
    names = sorted(atk, key=lambda a: (atk[a]["split"] != "dev", a))
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    for i, a in enumerate(names):
        r = atk[a]
        col = C1 if r["split"] == "dev" else (MUTED if r["same_algorithm_as_dev"] else C2)
        mk = "o" if r["split"] == "dev" else ("D" if r["same_algorithm_as_dev"] else "s")
        ax.errorbar(i, r["rate"] * 100, yerr=err(r),
                    fmt=mk, color=col, ms=5, elinewidth=1.2)
    for lab, col, mk in (("dev attacks (calibration partition)", C1, "o"),
                         ("eval, unseen algorithm", C2, "s"), ("eval, same algorithm as a dev attack", MUTED, "D")):
        ax.plot([], [], mk, color=col, label=lab)
    fa = e2["genuine_false_alarm"]["asvspoof_eval_bona_HELD_OUT"]
    ax.axhline(fa["rate"] * 100, color=INK2, lw=1)
    ax.text(-0.4, fa["rate"] * 100 + 2.5, f"eval bona fide stopped by S6: {fa['rate']*100:.1f}%",
            ha="left", fontsize=6.5, color=INK2)
    ax.set_xticks(range(len(names)), [f"{a}\n(={atk[a]['same_algorithm_as_dev']})" if atk[a]["same_algorithm_as_dev"]
                                      else a for a in names], fontsize=6.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Spoofs stopped by S6 (%)")
    ax.set_title(f"S6 synthetic-speech gate per attack (n = {atk[names[0]]['n']} dev / "
                 f"{atk[names[-1]]['n']} eval utterances each, 95% Wilson CI)", loc="left")
    ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.32))
    fig.tight_layout()
    save(fig, "fig_s6_per_attack")
    plt.close(fig)

    # F4: gate sensitivity (supplementary)
    S = np.array(sens)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for j, lab, col in ((2, "Eval spoof stopped", C2), (1, "Eval bona fide stopped", C1),
                        (3, "Browser genuine stopped", C3)):
        ax.plot(S[:, 0], S[:, j] * 100, color=col, label=lab)
    ax.axvline(GATE_LLR, color=INK2, lw=1)
    ax.text(GATE_LLR + 0.1, 92, "deployed\n-2.3", fontsize=6.5, color=INK2, va="top")
    ax.set_xlabel("Gate on calibrated LLR (fires at or below)")
    ax.set_ylabel("Utterances stopped (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper left", fontsize=6.5)
    ax.set_title("S6 operating curve (exploratory)", loc="left")
    fig.tight_layout()
    save(fig, "fig_s6_gate_sensitivity")
    plt.close(fig)

    # F5: enrolment size
    e3 = M.get("exp3_enrolment", {})
    if "by_n" in e3:
        Ns = [int(k) for k in e3["by_n"]]
        v = [e3["by_n"][str(k)] for k in Ns]
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
        ax = axes[0]
        m = np.array([x["eer_mean"] for x in v]) * 100
        lo_ = np.array([x["eer_draw0_speaker_boot_ci95"][0] for x in v]) * 100
        hi_ = np.array([x["eer_draw0_speaker_boot_ci95"][1] for x in v]) * 100
        ax.fill_between(Ns, lo_, hi_, color=C1, alpha=0.15, lw=0, label="95% speaker-bootstrap CI")
        ax.plot(Ns, m, "o-", color=C1, ms=4, label=f"mean of {30} enrolment draws")
        ax.set_xlabel("Enrolment utterances per speaker")
        ax.set_ylabel("Speaker-verification EER (%)")
        ax.set_xticks(Ns)
        ax.set_ylim(bottom=0)
        ax.set_title("(a) ECAPA-TDNN, ASVspoof 2019 LA eval (48 spk)", loc="left")
        ax.legend(loc="upper right", fontsize=6.5)
        ax = axes[1]
        ax.plot(Ns, [x["genuine_cos_median"] for x in v], "o-", color=C1, ms=4, label="genuine (target)")
        ax.plot(Ns, [x["impostor_cos_median"] for x in v], "s-", color=C2, ms=4, label="impostor (non-target)")
        ax.set_xlabel("Enrolment utterances per speaker")
        ax.set_ylabel("Median cosine to template")
        ax.set_xticks(Ns)
        ax.set_ylim(0, 1)
        ax.legend(loc="center right", fontsize=6.5)
        ax.set_title("(b) Both score distributions move", loc="left")
        fig.tight_layout()
        save(fig, "fig_enrolment_size")
        plt.close(fig)

    # F6: DET curves (studio) for ECAPA-only vs deployed fusion
    from scipy.stats import norm
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ticks = [0.5, 1, 2, 5, 10, 20, 40]
    for (name, (pos, neg)), col in zip(det.items(), (C1, C2, C3)):
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        fpr, tpr, _ = roc_curve(y, np.r_[pos, neg])
        fnr = 1 - tpr
        ok = (fpr > 0) & (fnr > 0)
        ax.plot(norm.ppf(fpr[ok]), norm.ppf(fnr[ok]), color=col, label=name)
    tk = norm.ppf(np.array(ticks) / 100)
    ax.set_xticks(tk, [str(t) for t in ticks]); ax.set_yticks(tk, [str(t) for t in ticks])
    ax.set_xlim(tk[0], tk[-1]); ax.set_ylim(tk[0], tk[-1])
    ax.set_xlabel("False acceptance (%) [non-target + spoof]")
    ax.set_ylabel("False rejection (%)")
    ax.set_title("SASV DET, ASVspoof 2019 LA eval", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=1, fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig_det_sasv")
    plt.close(fig)

    # F7: latency
    L = np.genfromtxt(OUT / "latency.csv", delimiter=",", skip_header=1)
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for j, lab, col, mk in ((1, "ECAPA-TDNN", C1, "o"), (2, "AASIST-L adapted", C2, "s"),
                            (3, "AASIST-L original", C3, "^")):
        ax.plot(L[:, 0], L[:, j], mk, color=col, ms=3, alpha=0.75, label=lab, mec="none")
    ax.set_xlabel("Clip duration (s)")
    ax.set_ylabel("Processing time (ms), CPU")
    ax.set_title(f"Per-model latency on this laptop (n = {len(L)})", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=6.5)
    fig.tight_layout()
    save(fig, "fig_latency")
    plt.close(fig)


# ----------------------------------------------------------------- main ---
def main():
    dev, ev = load_asv("fusion_dev_clean"), load_asv("fusion_eval_clean")
    cal3 = load_calibrators(ROOT / "models" / "calibrators_live.json")["L3"]
    model = FusionModel()
    R, Ecap = load_captures()
    uniq = capture_inventory(R, Ecap)
    thr, sets = exp1(dev, ev, uniq, cal3)
    sens = exp2(dev, ev, sets, cal3)
    exp3(ev, uniq, Ecap)
    exp4(uniq, Ecap, R)
    exp5(ev, model, cal3)
    det, mic_fused = exp6(dev, ev, uniq, Ecap, model, cal3)
    latency(R)
    figures(thr, sets, sens, det, mic_fused)
    M["generated"] = datetime.now().isoformat(timespec="seconds")
    (OUT / "audit_metrics.json").write_text(json.dumps(M, indent=1, default=float))
    print("wrote", (OUT / "audit_metrics.json").relative_to(ROOT))


if __name__ == "__main__":
    main()
