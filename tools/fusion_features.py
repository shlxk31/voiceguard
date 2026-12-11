"""
tools/fusion_features.py

Extracts the per-trial feature vectors the fusion experiment is trained and
evaluated on, from ASVspoof 2019 LA using its official ASV protocols
(target / non-target / spoof trials -- the SASV 2022 setup).

    .venv/bin/python tools/fusion_features.py --split dev
    .venv/bin/python tools/fusion_features.py --split eval
    .venv/bin/python tools/fusion_features.py --split eval --conditions opus8k_loss5,noise10,noise0 --small
    .venv/bin/python tools/fusion_features.py --split dev  --conditions opus8k_loss5,noise10 --small

Output: results/cache/fusion_<split>_<condition>.npz (gitignored; regenerable).

EVERY FEATURE IS A REAL MODEL OUTPUT, computed by src/auth/signal.py -- the
code the app runs:
    cos        ECAPA-TDNN cosine, test utterance vs the speaker's enrolment
               centroid (speech frames only)
    p_orig     original AASIST-L checkpoint, P(spoof), window mean
    p_adapt    domain-adapted checkpoint, P(spoof), live-path level
               normalisation, window mean
    speech_s, snr_db, clip     integrity layer measurements

SPEAKER INDEPENDENCE
dev and eval partitions have disjoint speakers by construction (10 dev target
speakers, 48 eval). Fusion models are fitted on dev only; eval is touched
once. Eval spoofs use attacks A07-A19, none of which appear in dev.

ENROLMENT
Three enrolment utterances per speaker (the first three listed in the
official .trn files) -- the same number the live app requires -- not all
eleven, so the trial scores resemble what deployment sees.

CONDITIONS (test audio only; enrolment stays clean, as it would in practice)
    clean          unmodified
    opus8k_loss5   Opus 8 kbps + 5% Gilbert-Elliott burst packet loss with PLC
                   (src/voip_sim/degrade.py). Jitter is not simulated
                   separately: after a jitter buffer, late packets are lost
                   packets, which this loss model already covers.
    noise10/noise0 additive white Gaussian noise at 10 dB / 0 dB SNR. No
                   real-noise corpus (e.g. MUSAN) is available offline, so
                   white noise is a conservative stand-in, not a substitute.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.auth import signal  # noqa: E402
from src.detector.integrity import analyse  # noqa: E402
from src.voip_sim.degrade import DegradationConfig, degrade  # noqa: E402

LA = ROOT / "data" / "raw" / "asvspoof2019_la"
PROTO = LA / "ASVspoof2019_LA_asv_protocols"
CACHE = ROOT / "results" / "cache"
SEED = 2019
#: trials per class (full run / --small run used for degraded conditions)
N_FULL = {"dev": (500, 500, 84), "eval": (600, 600, 46)}    # target, nontarget, per-attack
N_SMALL = {"dev": (100, 100, 17), "eval": (150, 150, 12)}
N_ENROL = 3


def apply_condition(a: np.ndarray, cond: str, rng) -> np.ndarray:
    if cond == "clean":
        return a
    if cond.startswith("opus"):
        return degrade(a, 16000, DegradationConfig(bitrate_kbps=8, packet_loss_rate=0.05)).astype(np.float32)
    if cond.startswith("noise"):
        snr = float(cond[5:])
        p = np.mean(a ** 2)
        return (a + rng.normal(0, np.sqrt(p / 10 ** (snr / 10)), len(a))).astype(np.float32)
    raise ValueError(cond)


def trials(split: str, small: bool):
    rows = [l.split() for l in open(PROTO / f"ASVspoof2019.LA.asv.{split}.gi.trl.txt")]
    rng = np.random.default_rng(SEED)
    nt, nn, na = (N_SMALL if small else N_FULL)[split]
    tgt = [r for r in rows if r[3] == "target"]
    non = [r for r in rows if r[3] == "nontarget"]
    out = [tgt[i] for i in rng.choice(len(tgt), nt, replace=False)]
    out += [non[i] for i in rng.choice(len(non), nn, replace=False)]
    for atk in sorted({r[2] for r in rows if r[3] == "spoof"}):
        pool = [r for r in rows if r[2] == atk]
        out += [pool[i] for i in rng.choice(len(pool), na, replace=False)]
    return out


def enrolment(split: str) -> dict[str, list[str]]:
    d = {}
    for g in ("female", "male"):
        for l in open(PROTO / f"ASVspoof2019.LA.asv.{split}.{g}.trn.txt"):
            spk, utts = l.split()
            d[spk] = utts.split(",")[:N_ENROL]
    return d


def browser():
    """
    Browser-domain sanity set from data/captures (NOT training data):
      target     `adapt` clips (one speaker, live browser mic), template = first 3 `live` clips
      nontarget  other users' unique live clips (shared sessions: label noise possible)
      playback   the 15 loudspeaker replays (replay is absent from the fusion's training data)
      iphone     recordings/live, attributed to the same speaker by project notes (unverified)
    """
    from tools.fit_live_calibrators import browser_clips
    live, playback = browser_clips()
    adapt = [c for c in live if c["user"] == "adapt"]
    enrol = [c for c in adapt if c["kind"] == "live"][:3]
    tmpl = np.mean([c["emb"] for c in enrol], axis=0)
    tmpl /= np.linalg.norm(tmpl)
    items = [(c["audio"], "adapt", "target") for c in adapt if c not in enrol]
    items += [(c["audio"], c["user"], "nontarget") for c in live if c["user"] in ("atharva", "damo", "demo")]
    items += [(c["audio"], "adapt", "playback") for c in playback]
    items += [(signal.decode(p.read_bytes()).audio, "adapt", "iphone")
              for p in sorted((ROOT / "recordings" / "live").glob("*.m4a"))]
    feats = []
    for x, spk, kind in items:
        ig = analyse(x)
        feats.append((float(tmpl @ signal.embed(x)), signal.l3_original_score(x)[0],
                      signal.l3_score(x)[0], ig.speech_s, ig.snr_db, ig.clipping_ratio))
    out = CACHE / "fusion_browser.npz"
    np.savez(out, X=np.array(feats), cols=np.array(["cos", "p_orig", "p_adapt", "speech_s", "snr_db", "clip"]),
             speaker=np.array([i[1] for i in items]), utt=np.array([str(j) for j in range(len(items))]),
             attack=np.array(["-"] * len(items)), kind=np.array([i[2] for i in items]))
    print(f"wrote {out.relative_to(ROOT)}: " + ", ".join(
        f"{k}={sum(i[2] == k for i in items)}" for k in ("target", "nontarget", "playback", "iphone")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("dev", "eval", "browser"), required=True)
    ap.add_argument("--conditions", default="clean")
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--part", default="0/1", help="k/n: process every n-th trial from k (parallel shards)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.split == "browser":
        return browser()
    flac = LA / f"ASVspoof2019_LA_{a.split}" / "flac"
    load = lambda u: sf.read(flac / f"{u}.flac")[0].astype(np.float32)  # noqa: E731

    k, n = (int(v) for v in a.part.split("/"))
    T = trials(a.split, a.small)[k::n]
    enrol = enrolment(a.split)
    cents = {}
    for spk in sorted({r[0] for r in T}):
        e = np.mean([signal.embed(load(u)) for u in enrol[spk]], axis=0)
        cents[spk] = e / np.linalg.norm(e)
    print(f"{a.split}: {len(T)} trials, {len(cents)} enrolled speakers", flush=True)

    for cond in a.conditions.split(","):
        out = CACHE / (f"fusion_{a.split}_{cond}{'_small' if a.small else ''}"
                       + (f".part{k}of{n}" if n > 1 else "") + ".npz")
        if out.exists():
            print("exists:", out.name)
            continue
        rng = np.random.default_rng(SEED)
        feats, cache, t0 = [], {}, time.time()
        for i, (spk, utt, atk, kind) in enumerate(T):
            if utt not in cache:
                x = apply_condition(load(utt), cond, rng)
                ig = analyse(x)
                cache[utt] = (signal.embed(x), signal.l3_original_score(x)[0],
                              signal.l3_score(x)[0], ig.speech_s, ig.snr_db, ig.clipping_ratio)
            emb, po, pa, sp, snr, clip = cache[utt]
            feats.append((float(cents[spk] @ emb), po, pa, sp, snr, clip))
            if i % 500 == 0:
                print(f"  {cond} {i}/{len(T)}  {time.time() - t0:.0f}s", flush=True)
        F = np.array(feats, dtype=np.float64)
        np.savez(out, X=F, cols=np.array(["cos", "p_orig", "p_adapt", "speech_s", "snr_db", "clip"]),
                 speaker=np.array([r[0] for r in T]), utt=np.array([r[1] for r in T]),
                 attack=np.array([r[2] for r in T]), kind=np.array([r[3] for r in T]))
        print(f"wrote {out.relative_to(ROOT)} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
