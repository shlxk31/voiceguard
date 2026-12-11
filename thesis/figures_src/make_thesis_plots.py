"""
thesis/figures_src/make_thesis_plots.py

Builds the two thesis-only data figures (per-attack S6 detection, replay probe) from the project's cached
model outputs. Nothing is typed in by hand: every plotted value is computed
here from

    results/cache/fusion_dev_clean.npz, fusion_eval_clean.npz   (tools/fusion_features.py)
    results/cache/audit_captures.npz      (research_audit/scripts/score_captures.py)
    models/fusion_model.json, models/calibrators_live.json      (deployed artefacts)

using the same loaders and statistics as research_audit/scripts/audit_analysis.py.

    cd <repo root>
    .venv/bin/python thesis/figures_src/make_thesis_plots.py

Writes thesis/figures/t_*.pdf (vector, for LaTeX) and
thesis/figures_src/png/*.png (300 dpi, for inspection).
The other data figures are those of the paper (finalpaper/figures_src/make_plots.py).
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

OUT = HERE.parent / "figures"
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



import json  # noqa: E402

# ------------------------------------------ S6 detection per attack --------
eval_attacks = sorted(set(eu["attack"][eu["kind"] == "spoof"]))
pa = lambda D: 1 / (1 + np.exp(D["X"]["lo_adapt"]))  # noqa: E731
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for i, a in enumerate(eval_attacks):
    m = eu["attack"] == a
    r = A.wilson(int((cal3.llr(pa(eu)[m]) <= GATE_LLR).sum()), int(m.sum()))
    col = GREY if a in A.KNOWN_EVAL else C1
    ax.barh(i, r["rate"] * 100, height=0.6, color=col)
    ax.errorbar(r["rate"] * 100, i, xerr=err(r), fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    ax.text(r["ci95"][1] * 100 + 1.5, i, f"{r['k']}/{r['n']}", va="center", fontsize=6.8, color=INK)
    print(f"  {a}: {r['k']}/{r['n']}")
ax.set_yticks(range(len(eval_attacks)),
              [f"{a} (= {A.KNOWN_EVAL[a]})" if a in A.KNOWN_EVAL else a for a in eval_attacks], fontsize=7)
ax.invert_yaxis()
ax.set_xlim(0, 110)
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.set_xlabel("Spoofed utterances stopped by the gate (%), with 95% interval")
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=C1, label="unseen algorithm"),
                   Patch(color=GREY, label="algorithm also used in training/dev")],
          loc="lower right", fontsize=6.8)
ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "t_s6_per_attack")

# ------------------------------------------------ replay probe --------------
probe = json.loads((ROOT / "research_audit" / "results" / "audit_metrics.json").read_text())[
    "exp4_replay"]["digital_edit_probe"]
edits = [("gain_-6dB", "Gain change, -6 dB"), ("trim_0.25s", "Trim first 0.25 s"),
         ("noise_40dB", "White noise, 40 dB"), ("opus_24kbps", "Opus re-encoding, 24 kb/s"),
         ("noise_20dB", "White noise, 20 dB"), ("telephone_8kHz", "Telephone band, 8 kHz")]
missing = [k for k, _ in edits if k not in probe]
if missing:
    raise SystemExit(f"probe keys not found: {missing}; available: {list(probe)}")
fig, ax = plt.subplots(figsize=(4.6, 2.1))
for i, (k, lab) in enumerate(edits):
    r = probe[k]["embedding_rule_catches"]
    ax.barh(i, r["rate"] * 100, height=0.55, color=C1)
    ax.errorbar(r["rate"] * 100, i, xerr=err(r), fmt="none", ecolor=INK, elinewidth=0.8, capsize=2)
    ax.text(r["ci95"][1] * 100 + 1.5, i, f"{r['k']}/{r['n']}", va="center", fontsize=6.8, color=INK)
    assert probe[k]["pcm_fingerprint_still_matches"]["k"] == 0
ax.set_yticks(range(len(edits)), [e[1] for e in edits], fontsize=7)
ax.invert_yaxis()
ax.set_xlim(0, 115)
ax.set_xticks([0, 20, 40, 60, 80, 100])
ax.set_xlabel("Edited copies still caught by the embedding rule (%), with 95% interval")
ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "t_replay_probe")
