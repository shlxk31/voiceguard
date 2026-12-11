"""
finalpaper/figures_src/make_plots.py

Builds the data figures of the paper (Figs. 3-6) from the project's cached
model outputs. Nothing is typed in by hand: every plotted value is computed
here from

    results/cache/fusion_dev_clean.npz, fusion_eval_clean.npz   (tools/fusion_features.py)
    results/cache/audit_captures.npz      (research_audit/scripts/score_captures.py)
    models/fusion_model.json, models/calibrators_live.json      (deployed artefacts)

using the same loaders and statistics as research_audit/scripts/audit_analysis.py.

    cd <repo root>
    .venv/bin/python finalpaper/figures_src/make_plots.py

Writes finalpaper/pdf/0{3,4,5,6}_*.pdf (vector, for LaTeX) and
finalpaper/figures_src/png/*.png (300 dpi, for inspection).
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

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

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


def pct_label(ax, x, y, r, horizontal=False, **kw):
    """Exact value and count next to the end of the 95% interval."""
    txt = f"{r['rate']*100:.1f}%\n({r['k']:,}/{r['n']:,})"
    if horizontal:
        ax.text(r["ci95"][1] * 100 + 1.5, y, txt.replace("\n", " "), va="center", ha="left",
                fontsize=6.8, color=INK, **kw)
    else:
        ax.text(x, r["ci95"][1] * 100 + 3.5, txt, ha="center", va="bottom", fontsize=6.8,
                color=INK, linespacing=1.05, **kw)


# ----------------------------------------------- Fig. 3 ECAPA cosine (studio) --
# One finding: ECAPA separates genuine speakers from impostors, but synthetic
# copies of the target voice score like the target.
t, n, s = (ev["kind"] == k for k in ("target", "nontarget", "spoof"))
fig, ax = plt.subplots(figsize=(COL1, 2.15))
bins = np.linspace(-0.2, 1.0, 49)
for mask, lab, col, ls in ((t, "genuine (same speaker)", C1, "-"),
                           (n, "impostor (other speaker)", C2, "-"),
                           (s, "synthetic copy of the speaker", GREY, "--")):
    v = ev["X"]["cos"][mask]
    ax.hist(v, bins=bins, histtype="step", color=col, lw=1.4, linestyle=ls,
            label=f"{lab}, $n$={mask.sum()}, median {np.median(v):.2f}")
ax.axvline(ecapa_thr, color=INK2, lw=0.9)
ymax = ax.get_ylim()[1] * 1.5
ax.set_ylim(0, ymax)
ax.text(ecapa_thr + 0.015, ymax * 0.6, f"ECAPA-only\nthreshold\n{ecapa_thr:.2f}", ha="left", va="top",
        fontsize=6.4, color=INK2)
ax.set_xlim(-0.2, 1.0)
ax.set_ylabel("Number of trials")
ax.set_xlabel("ECAPA-TDNN cosine similarity to the enrolled voiceprint")
ax.legend(loc="upper left", handlelength=1.6, fontsize=6.6)
fig.tight_layout()
save(fig, "03_ecapa_cosine")
print("  ECAPA medians studio t/n/s:", [round(float(np.median(ev['X']['cos'][k])), 3) for k in (t, n, s)],
      "browser owner/others/playback:", [round(float(np.median(cosv(x))), 3) for x in (owner_test, others, playback)],
      "thr", round(ecapa_thr, 3), "owner>=thr", int((cosv(owner_test) >= ecapa_thr).sum()))

# ------------------------------------ Fig. 4 original vs adapted AASIST-L --
# One finding: the adaptation removes most false alarms on genuine browser
# speech, and costs detection of unseen studio attacks.
spoof_det = {m: A.wilson(int((eu["X"][f"lo_{m}"][eu["kind"] == "spoof"] < thr[m]).sum()),
                         int((eu["kind"] == "spoof").sum())) for m in ("orig", "adapt")}
mic_fa = {m: called(live, m) for m in ("orig", "adapt")}
fig, axes = plt.subplots(1, 2, figsize=(COL1, 2.25), sharey=True)
for ax, data, title in ((axes[0], mic_fa, "(a) Genuine browser speech\nwrongly flagged (lower is better)"),
                        (axes[1], spoof_det, "(b) Unseen studio attacks\ndetected (higher is better)")):
    for i, (m, col) in enumerate((("orig", C1), ("adapt", C2))):
        r = data[m]
        ax.bar(i, r["rate"] * 100, width=0.56, color=col)
        ax.errorbar(i, r["rate"] * 100, yerr=err(r), fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5)
        pct_label(ax, i, None, r)
    ax.set_xticks([0, 1], ["Original", "Adapted"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_title(title, fontsize=7.4)
    ax.grid(axis="x", visible=False)
axes[0].set_ylim(0, 118)
axes[0].set_yticks([0, 20, 40, 60, 80, 100])
axes[0].set_ylabel("Share of clips (%)")
fig.tight_layout(w_pad=1.0)
save(fig, "04_aasist_domain")
print("  AASIST browser FA:", {m: (r["k"], r["n"]) for m, r in mic_fa.items()},
      "studio spoof det:", {m: (r["k"], r["n"]) for m, r in spoof_det.items()})

# ------------------------------------------------- Fig. 5 S6 gate --------
# One finding: the gate rarely fires on genuine speech but stops only about
# half of unseen studio attacks.
pa = lambda D: 1 / (1 + np.exp(D["X"]["lo_adapt"]))  # noqa: E731
bona_ev = cal3.llr(pa(eu)[eu["kind"] != "spoof"]) <= GATE_LLR
spf_ev = cal3.llr(pa(eu)[eu["kind"] == "spoof"]) <= GATE_LLR
rows = [("Genuine browser speech\n(false alarm)", gate(live), C2),
        ("Genuine studio speech\n(false alarm)", A.wilson(int(bona_ev.sum()), len(bona_ev)), C2),
        ("Unseen studio attacks\n(stopped)", A.wilson(int(spf_ev.sum()), len(spf_ev)), C1)]
fig, ax = plt.subplots(figsize=(COL1, 1.55))
for i, (lab, r, col) in enumerate(rows):
    ax.barh(i, r["rate"] * 100, height=0.5, color=col)
    ax.errorbar(r["rate"] * 100, i, xerr=err(r), fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5)
    pct_label(ax, None, i, r, horizontal=True)
ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7)
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("Utterances on which the gate fired (%), with 95% interval")
ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "05_s6_gate")
print("  S6:", [(r[0].split(chr(10))[0], r[1]["k"], r[1]["n"]) for r in rows])

# ------------------------------------------- Fig. 6 enrolment size --------
# One finding: more enrolment speech lowers the speaker-verification EER, but
# the gain beyond a few utterances is small compared with its uncertainty.
import json  # noqa: E402
by_n = json.loads((ROOT / "research_audit" / "results" / "audit_metrics.json").read_text())[
    "exp3_enrolment"]["by_n"]
ns = sorted(by_n, key=int)
mean = np.array([by_n[k]["eer_mean"] * 100 for k in ns])
lo_ = np.array([by_n[k]["eer_draw_range_2.5_97.5"][0] * 100 for k in ns])
hi_ = np.array([by_n[k]["eer_draw_range_2.5_97.5"][1] * 100 for k in ns])
secs = [by_n[k]["mean_enrolment_speech_s"] for k in ns]
fig, ax = plt.subplots(figsize=(COL1, 1.85))
x = np.arange(len(ns))
ax.errorbar(x, mean, yerr=[mean - lo_, hi_ - mean], fmt="o-", color=C1, ms=4.5, lw=1.3,
            elinewidth=0.9, capsize=2.5, ecolor=INK2)
for xi, v in zip(x, mean):
    ax.text(xi + 0.12, v + 0.03, f"{v:.2f}", fontsize=6.6, color=INK, va="bottom")
ax.set_xticks(x, [f"{k}\n({s:.0f} s)" for k, s in zip(ns, secs)])
ax.set_xlabel("Enrolment utterances (mean speech duration)")
ax.set_ylabel("SV-EER (%)")
ax.set_ylim(0, max(hi_) * 1.2)
fig.tight_layout()
save(fig, "06_enrolment")
print("  enrolment:", [(k, round(m, 2)) for k, m in zip(ns, mean)])
