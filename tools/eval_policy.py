"""
tools/eval_policy.py

Evaluates the complete decision POLICY of the deployed model
(models/fusion_model.json), not just the fused score: per-utterance
synthetic-speech gate (S6), reject threshold, accept threshold, and up to two
rounds of spoken-digit challenge in which the request's utterances are
averaged.

    .venv/bin/python tools/eval_policy.py

Inputs are the feature files written by tools/fusion_features.py (dev, eval,
browser). Writes results/policy_eval.json.

SEQUENCES
A challenged request consists of several utterances from ONE source, so they
are drawn within groups: the genuine speaker; one impostor speaker against one
claimed speaker (true speaker from the CM protocol); one attack system against
one claimed speaker. Utterances of the same source are correlated, which is
exactly what averaging must be tested against.

WHAT THE BROWSER PART CAN SHOW
The `adapt` folder is the only browser capture with a trustworthy
single-speaker label; its sequences give genuine-user rates on real
microphone audio. Other users' folders contain shared-session clips, so their
false-acceptance rate is an upper bound, and there is no browser-domain
synthetic speech at all.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import tools.fusion_experiment as E  # noqa: E402
from src.risk.calibration import load_calibrators  # noqa: E402
from src.risk.fusion import FusionModel  # noqa: E402
from src.auth.service import GATE_LLR  # noqa: E402

CM = ROOT / "data" / "raw" / "asvspoof2019_la" / "ASVspoof2019_LA_cm_protocols"
OUT = ROOT / "results" / "policy_eval.json"
ROUNDS = 2
N_SEQ = 60          # sequences drawn per source group


def fused(model: FusionModel, D) -> np.ndarray:
    return np.array([model.llr({c: float(D["X"][c][i]) for c in model.features})
                     for i in range(len(D["y"]))])


def gate(cal, D) -> np.ndarray:
    p = 1 / (1 + np.exp(D["X"]["lo_adapt"]))
    return np.array([cal.llr(float(x)) <= GATE_LLR for x in p])


def sequences(D, utt, spk_of, rng):
    g = defaultdict(list)
    for i, (k, spk, atk) in enumerate(zip(D["kind"], D["speaker"], D["attack"])):
        src = spk_of.get(utt[i], "?") if k == "nontarget" else atk if k == "spoof" else spk
        g[(str(k), str(spk), str(src))].append(i)
    out = defaultdict(list)
    for (k, *_), idx in g.items():
        if len(idx) > ROUNDS:
            out[k] += [rng.choice(idx, ROUNDS + 1, replace=False) for _ in range(N_SEQ)]
    return {k: np.array(v) for k, v in out.items()}


def policy(f, g, seq, acc, rej) -> np.ndarray:
    """A accepted, R rejected, S stopped as synthetic, M non-voice factor needed."""
    out = []
    for q in seq:
        r = "M"
        for n in range(1, ROUNDS + 2):
            i = q[n - 1]
            if g[i]:
                r = "S"; break
            if f[i] < rej:
                r = "R"; break
            if f[q[:n]].mean() >= acc:
                r = "A"; break
        out.append(r)
    return np.array(out)


def rates(r) -> dict:
    return {"n": int(len(r)), **{k: float(np.mean(r == c)) for k, c in
                                 (("accepted", "A"), ("rejected", "R"),
                                  ("stopped_synthetic", "S"), ("non_voice_factor", "M"))}}


def main():
    model = FusionModel()
    acc, rej = model.thresholds.tau_allow, model.thresholds.tau_deny
    cal = load_calibrators(ROOT / "models" / "calibrators_live.json")["L3"]
    spk_of = {}
    for split in ("dev", "eval"):
        for line in open(CM / f"ASVspoof2019.LA.cm.{split}.trl.txt"):
            p = line.split()
            spk_of[p[1]] = p[0]
    R = {"model": {"features": model.features, "accept": acc, "reject": rej,
                   "synthetic_gate_llr": GATE_LLR, "challenge_rounds": ROUNDS}}

    ev = E.load("fusion_eval_clean")
    utt = np.load(E.CACHE / "fusion_eval_clean.npz")["utt"]
    f, g = fused(model, ev), gate(cal, ev)
    seq = sequences(ev, utt, spk_of, np.random.default_rng(1))
    R["eval_policy"] = {k: rates(policy(f, g, seq[k], acc, rej)) for k in ("target", "nontarget", "spoof")}
    R["eval_single_utterance_spoof_pass_by_attack"] = {
        str(a): float(np.mean((f[ev["attack"] == a] >= acc) & ~g[ev["attack"] == a]))
        for a in sorted(set(ev["attack"][ev["kind"] == "spoof"]))}

    # Would a lower accept threshold for averaged utterances be justified? Derived
    # on dev out-of-fold scores: FAR 1% among attack sequences reaching stage n.
    dev = E.load("fusion_dev_clean")
    hp = json.loads((ROOT / "models" / "fusion_model.json").read_text())["hyperparameters"]
    s_dev = E.logit(E.oof("LR", hp, E.mat(dev, model.features), dev["y"], dev["speaker"]))
    seq_d = sequences(dev, np.load(E.CACHE / "fusion_dev_clean.npz")["utt"], spk_of, np.random.default_rng(0))
    att = np.concatenate([seq_d["nontarget"], seq_d["spoof"]])
    R["dev_threshold_for_n_utterances"] = {}
    for n in (2, 3):
        reach = [s_dev[q[:n]].mean() for q in att
                 if rej <= s_dev[q[0]] < acc and all(s_dev[q[i]] >= rej for i in range(1, n))
                 and all(s_dev[q[:m]].mean() < acc for m in range(2, n))]
        R["dev_threshold_for_n_utterances"][str(n)] = {
            "attack_sequences": len(reach), "far1pct_threshold": float(np.quantile(reach, 0.99))}

    B = E.load("fusion_browser")
    fb, gb = fused(model, B), gate(cal, B)
    rng = np.random.default_rng(2)
    tgt = np.flatnonzero(B["kind"] == "target")
    seq_b = np.array([rng.choice(tgt, ROUNDS + 1, replace=False) for _ in range(2000)])
    R["browser_genuine_policy"] = rates(policy(fb, gb, seq_b, acc, rej))
    R["browser_single_utterance"] = {
        k: {"n": int(m.sum()), "accept": float(np.mean(fb[m] >= acc)), "reject": float(np.mean(fb[m] < rej)),
            "stopped_synthetic": float(np.mean(gb[m]))}
        for k in ("target", "nontarget", "playback", "iphone") if (m := B["kind"] == k).any()}
    OUT.write_text(json.dumps(R, indent=1))

    print(f"accept >= {acc:+.2f}, reject < {rej:+.2f}, synthetic gate L3 LLR <= {GATE_LLR}")
    for k, v in R["eval_policy"].items():
        print(f"  eval {k:9s} n={v['n']:5d}  accepted {v['accepted']*100:5.1f}%  rejected {v['rejected']*100:5.1f}%"
              f"  synthetic {v['stopped_synthetic']*100:5.1f}%  non-voice factor {v['non_voice_factor']*100:5.1f}%")
    v = R["browser_genuine_policy"]
    print(f"  browser genuine sequences n={v['n']}: accepted {v['accepted']*100:.1f}%  rejected {v['rejected']*100:.1f}%"
          f"  synthetic {v['stopped_synthetic']*100:.1f}%  non-voice factor {v['non_voice_factor']*100:.1f}%")
    for k, v in R["browser_single_utterance"].items():
        print(f"  browser single {k:9s} n={v['n']:2d}: accept {v['accept']*100:5.1f}%  reject {v['reject']*100:5.1f}%"
              f"  synthetic {v['stopped_synthetic']*100:5.1f}%")
    print("  dev threshold that FAR 1% would need for averaged utterances:", R["dev_threshold_for_n_utterances"])
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
