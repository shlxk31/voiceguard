"""
research_audit/scripts/score_captures.py

Re-scores EVERY microphone recording in the project through the app's own
code (src/auth/signal.py), so the audit does not depend on any earlier
scratch file. One process, low thread count.

    nice -n 10 .venv/bin/python research_audit/scripts/score_captures.py

Output: results/cache/audit_captures.npz  (gitignored: it holds ECAPA
embeddings, which are biometric data and must never be committed).

Per file: path, folder user, folder kind, extension, SHA-256 of the decoded
16 kHz PCM (the same fingerprint S1 uses), integrity measurements, ECAPA
embedding, and three AASIST-L scores:
    p_orig       original checkpoint, deployed preprocessing (no level norm)
    p_orig_norm  original checkpoint on LEVEL-NORMALISED audio (control: the
                 adapted model gets level normalisation in the app, so this
                 separates "different weights" from "different preprocessing")
    p_adapt      adapted checkpoint, deployed preprocessing (level norm)
plus L2 (display-only) and per-layer latency.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(2)

from src.auth import signal  # noqa: E402
from src.detector.integrity import analyse  # noqa: E402

OUT = ROOT / "results" / "cache" / "audit_captures.npz"


def files():
    for p in sorted((ROOT / "data" / "captures").glob("*/*/*")):
        if p.name.startswith("."):
            continue
        yield p, p.parts[-3], p.parts[-2]
    for p in sorted((ROOT / "recordings").glob("*/*")):
        if p.name.startswith("."):
            continue
        yield p, "recordings", p.parts[-2]          # live (iPhone) / playback


def main():
    rows, t0 = [], time.time()
    for p, user, kind in files():
        r = dict(path=str(p.relative_to(ROOT)), user=user, kind=kind, ext=p.suffix.lower())
        try:
            d = signal.decode(p.read_bytes())
        except Exception as exc:  # noqa: BLE001
            r.update(decode_error=str(exc))
            rows.append(r)
            continue
        x = d.audio
        ig = analyse(x, source_rate=d.source_rate, source_codec=d.codec)
        r.update(sha=d.sha256, duration_s=ig.duration_s, speech_s=ig.speech_s, snr_db=ig.snr_db,
                 clip=ig.clipping_ratio, quality=ig.quality, usable=bool(ig.usable),
                 flags="; ".join(ig.flags))
        t = time.perf_counter(); r["emb"] = signal.embed(x); r["ms_embed"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter(); r["p_adapt"] = signal.l3_score(x)[0]; r["ms_adapt"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter(); r["p_orig"] = signal.l3_original_score(x)[0]; r["ms_orig"] = (time.perf_counter() - t) * 1000
        r["p_orig_norm"] = signal._windowed(signal.aasist_original(), signal.level_normalise(x))[0]
        l2, note = signal.l2_score(x)
        r["p_l2"] = np.nan if l2 is None else l2
        rows.append(r)
        print(f"{len(rows):4d} {r['path']}  {time.time() - t0:.0f}s", flush=True)

    keys = sorted({k for r in rows for k in r if k != "emb"})
    out = {k: np.array([r.get(k, np.nan if k.startswith(("p_", "ms_", "snr", "speech", "dur", "clip")) else "")
                        for r in rows]) for k in keys}
    out["emb"] = np.array([r["emb"] if "emb" in r else np.full(192, np.nan) for r in rows], dtype=np.float32)
    np.savez(OUT, **out)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(rows)} files, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
