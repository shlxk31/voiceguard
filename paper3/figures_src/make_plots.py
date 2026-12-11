"""
paper3/figures_src/make_plots.py

Builds the data figures of the paper (Figs. 3-6) from the project's cached
model outputs. Nothing is typed in by hand: every plotted value is computed
here from

    results/cache/fusion_dev_clean.npz, fusion_eval_clean.npz   (tools/fusion_features.py)
    results/cache/audit_captures.npz      (research_audit/scripts/score_captures.py)
    models/fusion_model.json, models/calibrators_live.json      (deployed artefacts)

using the same loaders and statistics as research_audit/scripts/audit_analysis.py.

    cd <repo root>
    .venv/bin/python paper3/figures_src/make_plots.py

Writes paper3/pdf/0{3,4,5,6}_*.pdf (vector, for LaTeX) and
paper3/figures_src/png/*.png (300 dpi, for inspection).
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research_audit" / "scripts"))
sys.path.insert(0, str(ROOT))

import audit_analysis as A  # noqa: E402
import tools.fusion_experiment as FE  # noqa: E402
from src.auth.service import GATE_LLR  # noqa: E402
from src.risk.calibration import load_calibrators  # noqa: E402
from src.risk.fusion import FusionModel  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

OUT = HERE.parent / "pdf"
PNG = HERE / "png"
OUT.mkdir(exist_ok=True)
PNG.mkdir(exist_ok=True)

# one validated categorical palette (blue, orange, aqua) + neutral grey,
# always paired with distinct markers so figures survive greyscale print
C1, C2, C3, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#898781"
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
COL1, COL2 = 3.5, 7.16          # IEEE single / double column width (in)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIX Two Text"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 1.3, "pdf.fonttype": 42, "savefig.facecolor": "white",
    "axes.titlelocation": "left"})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(PNG / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", (OUT / f"{name}.pdf").relative_to(ROOT))


def err(r):
    return [[max(0.0, (r["rate"] - r["ci95"][0]) * 100)], [max(0.0, (r["ci95"][1] - r["rate"]) * 100)]]


# ------------------------------------------------------------------ data --
dev, ev = A.load_asv("fusion_dev_clean"), A.load_asv("fusion_eval_clean")
cal3 = load_calibrators(ROOT / "models" / "calibrators_live.json")["L3"]
model = FusionModel()
R, Ecap = A.load_captures()
A.M.clear()
uniq = A.capture_inventory(R, Ecap)
live = [c for c in uniq if c["usable"] and c["set"] == "live_browser"]
outside = [c for c in live if not c["in_calibration_folders"]]
iphone = [c for c in uniq if c["usable"] and c["set"] == "iphone_finetune"]
playback = [c for c in uniq if c["usable"] and c["set"] == "playback_browser"]

# owner template: first three `adapt/live` clips (as in tools/fusion_features.py)
own_live = sorted([c for c in live if c["path"].startswith("data/captures/adapt/live")],
                  key=lambda c: c["ts"])[:3]
tmpl = Ecap[[c["i"] for c in own_live]].mean(0)
tmpl /= np.linalg.norm(tmpl)
owner_test = [c for c in live if c["user"] == "adapt" and c not in own_live]
others = [c for c in live if c["user"] != "adapt"]
cosv = lambda cs: np.array([float(Ecap[c["i"]] @ tmpl) for c in cs])  # noqa: E731
ecapa_thr = FE.threshold_at_far(dev["X"]["cos"], dev["y"])

du, eu = A.unique_utts(dev), A.unique_utts(ev)
thr = {}
for m in ("orig", "adapt"):
    b, s = du["X"][f"lo_{m}"][du["kind"] != "spoof"], du["X"][f"lo_{m}"][du["kind"] == "spoof"]
    thr[m] = A.eer(b, s)[1]


def called(cs, m):
    v = A.lo([c[f"p_{m}"] for c in cs]) < thr[m]
    return A.wilson(int(v.sum()), len(cs))


def gate(cs):
    return A.wilson(int((cal3.llr(np.array([c["p_adapt"] for c in cs])) <= GATE_LLR).sum()), len(cs))


# --------------------------------------------------- Fig. 3 ECAPA cosine --
t, n, s = (ev["kind"] == k for k in ("target", "nontarget", "spoof"))
fig, axes = plt.subplots(2, 1, figsize=(COL1, 3.35), sharex=True)
bins = np.linspace(-0.2, 1.0, 49)
ax = axes[0]
for v, lab, col, ls in ((ev["X"]["cos"][t], f"target ($n$={t.sum()})", C1, "-"),
                        (ev["X"]["cos"][n], f"non-target ($n$={n.sum()})", C2, "-"),
                        (ev["X"]["cos"][s], f"spoof A07–A19 ($n$={s.sum()})", C3, "-")):
    ax.hist(v, bins=bins, density=True, histtype="step", color=col, lw=1.4, label=lab, linestyle=ls)
ax.axvline(ecapa_thr, color=INK2, lw=0.9)
ax.text(ecapa_thr + 0.02, ax.get_ylim()[1] * 0.62, f"studio\nthreshold\n{ecapa_thr:.2f}",
        ha="left", va="top", fontsize=6.3, color=INK2)
ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
ax.set_ylabel("Density")
ax.set_title("(a) ASVspoof 2019 LA eval, 48 speakers (studio)")
ax.legend(loc="upper left", handlelength=1.4)
ax = axes[1]
for v, lab, col in ((cosv(owner_test), f"main speaker, held-out ($n$={len(owner_test)})", C1),
                    (cosv(others), f"other folders, mixed labels ($n$={len(others)})", C2),
                    (cosv(playback), f"loudspeaker playback ($n$={len(playback)})", C3)):
    ax.hist(v, bins=bins, density=True, histtype="step", color=col, lw=1.4, label=lab)
ax.axvline(ecapa_thr, color=INK2, lw=0.9)
ax.set_ylabel("Density")
ax.set_xlabel(r"ECAPA-TDNN cosine to enrolment centroid, $\cos(\mathbf{c},\mathbf{e})$")
ax.set_title("(b) Browser microphone, template from 3 clips")
ax.legend(loc="upper left", handlelength=1.4)
fig.tight_layout(h_pad=0.6)
save(fig, "03_ecapa_cosine")
print("  ECAPA medians studio t/n/s:", [round(float(np.median(ev['X']['cos'][k])), 3) for k in (t, n, s)],
      "browser owner/others/playback:", [round(float(np.median(cosv(x))), 3) for x in (owner_test, others, playback)],
      "thr", round(ecapa_thr, 3), "owner>=thr", int((cosv(owner_test) >= ecapa_thr).sum()))

# --------------------------------------- Fig. 4 original vs adapted AASIST --
fig = plt.figure(figsize=(COL2, 2.25))
gs = fig.add_gridspec(1, 3, width_ratios=[1.45, 1, 1], wspace=0.32)
ax = fig.add_subplot(gs[0])
rows = [("Browser mic,\nall unique", live), ("Browser mic, outside\ncalibration folders", outside),
        ("iPhone (adaptation\ntraining data)", iphone)]
st = {}
for m in ("orig", "adapt"):
    b = eu["X"][f"lo_{m}"][eu["kind"] != "spoof"]
    st[m] = A.wilson(int((b < thr[m]).sum()), len(b))
b_llr = cal3.llr(1 / (1 + np.exp(eu["X"]["lo_adapt"][eu["kind"] != "spoof"])))
st["s6"] = A.wilson(int((b_llr <= GATE_LLR).sum()), len(b_llr))
labels = [r[0] for r in rows] + ["Studio eval\nbona fide"]
series = (("Original AASIST-L", "orig", C1, "o"), ("Adapted AASIST-L", "adapt", C2, "s"),
          ("S6 gate (adapted, 10:1)", "s6", C3, "^"))
for j, (lab, key, col, mk) in enumerate(series):
    for i in range(len(labels)):
        if i < len(rows):
            cs = rows[i][1]
            r = gate(cs) if key == "s6" else called(cs, key)
        else:
            r = st[key]
        y = i + (j - 1) * 0.24
        ax.errorbar(r["rate"] * 100, y, xerr=err(r), fmt=mk, color=col, ms=4.2, elinewidth=1.1,
                    capsize=0, label=lab if i == 0 else None)
        ax.text(r["ci95"][1] * 100 + 2, y, f"{r['k']}/{r['n']}", va="center", fontsize=5.8,
                color=INK2)
ax.set_yticks(range(len(labels)), labels, fontsize=6.5)
ax.invert_yaxis()
ax.set_xlim(0, 118)
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.set_xlabel("Genuine speech called synthetic (%), 95% Wilson CI")
ax.set_title("(a) False alarms on genuine speech")
ax.legend(loc="lower right", fontsize=6, handletextpad=0.3, borderaxespad=0.2)
hb = np.linspace(-12, 12, 49)
for k, (m, title) in enumerate((("orig", "(b) Original AASIST-L"), ("adapt", "(c) Adapted AASIST-L"))):
    ax = fig.add_subplot(gs[k + 1])
    bona = eu["X"][f"lo_{m}"][eu["kind"] != "spoof"]
    spoof = eu["X"][f"lo_{m}"][eu["kind"] == "spoof"]
    mic = A.lo([c[f"p_{m}"] for c in live])
    for v, lab, col in ((bona, f"studio bona fide ($n$={len(bona)})", C1),
                        (spoof, f"studio spoof ($n$={len(spoof)})", C2),
                        (mic, f"browser genuine ($n$={len(mic)})", C3)):
        ax.hist(np.clip(v, -12, 12), bins=hb, density=True, histtype="step", color=col, lw=1.3, label=lab)
    ax.axvline(thr[m], color=INK2, lw=0.9)
    ax.set_ylim(0, 0.62)
    if k == 0:
        ax.text(thr[m] + 0.4, 0.6, "dev EER\nthreshold", fontsize=6, color=INK2, va="top")
    else:
        ax.text(thr[m] - 0.4, 0.6, "dev EER\nthreshold", fontsize=6, color=INK2, va="top", ha="right")
    ax.set_xlabel(r"log-odds bona fide, $\ell$ (clipped at $\pm$12)")
    ax.set_title(title)
    if k == 0:
        ax.set_ylabel("Density")
    else:
        ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.82), fontsize=6, borderaxespad=0.1,
                  handlelength=1.2)
save(fig, "04_aasist_domain")

# ------------------------------------------------- Fig. 5 S6 per attack --
eval_attacks = sorted(set(eu["attack"][eu["kind"] == "spoof"]))
dev_attacks = sorted(set(du["attack"][du["kind"] == "spoof"]))
pa = lambda D: 1 / (1 + np.exp(D["X"]["lo_adapt"]))  # noqa: E731
fig, ax = plt.subplots(figsize=(COL1, 3.05))
names = dev_attacks + eval_attacks
for i, a in enumerate(names):
    D = du if a in dev_attacks else eu
    m = D["attack"] == a
    g = cal3.llr(pa(D)[m]) <= GATE_LLR
    r = A.wilson(int(g.sum()), int(m.sum()))
    if a in dev_attacks:
        col, mk = C1, "o"
    elif a in A.KNOWN_EVAL:
        col, mk = GREY, "D"
    else:
        col, mk = C2, "s"
    ax.errorbar(r["rate"] * 100, i, xerr=err(r), fmt=mk, color=col, ms=3.8, elinewidth=1.0, capsize=0)
ax.axvline(st["s6"]["rate"] * 100, color=INK2, lw=0.9,
           label=f"eval bona fide stopped by S6 ({st['s6']['rate']*100:.1f}%)")
ax.set_yticks(range(len(names)), [f"{a} (={A.KNOWN_EVAL[a]})" if a in A.KNOWN_EVAL else a for a in names],
              fontsize=6.3)
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("Spoofed utterances stopped by S6 (%), 95% Wilson CI")
for lab, col, mk in (("dev attacks, $n$=84 each (calibration partition)", C1, "o"),
                     ("eval, unseen algorithm, $n$=46 each", C2, "s"),
                     ("eval, algorithm also used in dev", GREY, "D")):
    ax.plot([], [], mk, color=col, ms=3.8, label=lab)
ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.21), fontsize=6.3, ncol=1)
fig.tight_layout()
save(fig, "05_s6_attacks")

# ------------------------------------------------------- Fig. 6 SASV DET --
f_dep = A.deployed_scores(model, ev)
cols3 = FE.FEATURE_SETS["ecapa+orig+adapt"]
Xd = np.column_stack([dev["X"][c] for c in cols3])
Xe = np.column_stack([ev["X"][c] for c in cols3])
cv = []
for hp in FE.GRIDS["LR"]:
    sc = FE.logit(FE.oof("LR", hp, Xd, dev["y"], dev["speaker"]))
    cv.append((A.eer(sc[dev["y"] == 1], sc[dev["y"] == 0])[0], hp["C"], sc))
_, C_best, s_oof3 = min(cv, key=lambda q: q[0])
p3, _ = FE.fit_predict("LR", {"C": C_best}, Xd, dev["y"], Xe, dev["speaker"])
f3 = FE.logit(p3)
neg = n | s
fig, ax = plt.subplots(figsize=(COL1, 2.95))
ticks = [0.5, 1, 2, 5, 10, 20, 40]
tk = norm.ppf(np.array(ticks) / 100)
for name, sc, thr_op, col, ls in (
        ("ECAPA cosine alone", ev["X"]["cos"], ecapa_thr, C1, "-"),
        ("LR [ECAPA + original + adapted]", f3, FE.threshold_at_far(s_oof3, dev["y"]), C3, "-"),
        ("Deployed LR [ECAPA + adapted]", f_dep, model.thresholds.tau_allow, C2, "-")):
    y = np.r_[np.ones(t.sum()), np.zeros(neg.sum())]
    fpr, tpr, _ = roc_curve(y, np.r_[sc[t], sc[neg]])
    fnr = 1 - tpr
    ok = (fpr > 0) & (fnr > 0)
    ax.plot(norm.ppf(fpr[ok]), norm.ppf(fnr[ok]), color=col, ls=ls, label=name)
    far, frr = np.mean(sc[neg] >= thr_op), np.mean(sc[t] < thr_op)
    if 0.005 < far < 0.4 and 0.005 < frr < 0.4:
        ax.plot(norm.ppf(far), norm.ppf(frr), "o", color=col, ms=5, mec="white", mew=0.8)
    print(f"  {name}: op FAR {far*100:.1f}% FRR {frr*100:.1f}%")
ax.set_xticks(tk, [str(x) for x in ticks])
ax.set_yticks(tk, [str(x) for x in ticks])
ax.set_xlim(tk[0], tk[-1])
ax.set_ylim(tk[0], tk[-1])
ax.set_xlabel("False acceptance (%), non-target + spoof trials")
ax.set_ylabel("False rejection (%)")
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), fontsize=6.6)
fig.tight_layout()
save(fig, "06_det")
