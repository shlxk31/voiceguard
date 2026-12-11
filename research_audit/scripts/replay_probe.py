"""
research_audit/scripts/replay_probe.py

Experiment 4, controlled probe: does the EMBEDDING near-duplicate rule
(ECAPA cosine >= REPLAY_COSINE, src/auth/service.py) add anything beyond the
exact PCM fingerprint (SHA-256 of decoded 16-bit PCM)?

The project's own data contains only bit-exact re-submissions (caught by the
fingerprint by construction) and physical loudspeaker replays. Neither shows
what happens to a DIGITALLY EDITED copy of a previously presented recording,
which is the case the embedding rule exists for. This probe applies small,
attacker-cheap edits to every unique genuine browser clip and measures, for
each edit: does the PCM fingerprint still match, and what is the ECAPA cosine
between the edited copy and the original?

This is NOT a physical replay experiment and is reported as a probe.

    nice -n 10 .venv/bin/python research_audit/scripts/replay_probe.py

Writes results/cache/audit_replay_probe.npz (no embeddings, only scores).
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(2)

from src.auth import signal  # noqa: E402
from src.voip_sim.degrade import DegradationConfig, encode_decode_opus  # noqa: E402

SR = 16000


def sha(a):
    return hashlib.sha256(np.clip(a * 32767, -32768, 32767).astype(np.int16).tobytes()).hexdigest()


def noise(a, snr_db, rng):
    p = np.mean(a ** 2)
    return (a + rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), len(a))).astype(np.float32)


TRANSFORMS = {
    "gain_-6dB": lambda a, r: (a * 0.5).astype(np.float32),
    "noise_40dB": lambda a, r: noise(a, 40, r),
    "noise_20dB": lambda a, r: noise(a, 20, r),
    "trim_0.25s": lambda a, r: a[int(0.25 * SR):],
    "opus_24kbps": lambda a, r: encode_decode_opus(a, SR, DegradationConfig(bitrate_kbps=24)).astype(np.float32),
    "telephone_8kHz": lambda a, r: resample_poly(resample_poly(a, 1, 2), 2, 1).astype(np.float32)[:len(a)],
}


def main():
    C = np.load(ROOT / "results" / "cache" / "audit_captures.npz")
    seen, picks = set(), []
    for i, p in enumerate(C["path"]):
        if (C["usable"][i] and C["ext"][i] == ".webm" and C["kind"][i] != "playback"
                and C["sha"][i] not in seen):
            seen.add(C["sha"][i])
            picks.append(i)
    rng = np.random.default_rng(0)
    rows = []
    for i in picks:
        x = signal.decode((ROOT / str(C["path"][i])).read_bytes()).audio
        e0 = signal.embed(x)
        for name, fn in TRANSFORMS.items():
            y = fn(x, rng)
            rows.append((str(C["path"][i]), name, sha(y) == C["sha"][i], float(e0 @ signal.embed(y))))
        print(len(rows), flush=True)
    np.savez(ROOT / "results" / "cache" / "audit_replay_probe.npz",
             path=np.array([r[0] for r in rows]), transform=np.array([r[1] for r in rows]),
             sha_match=np.array([r[2] for r in rows]), cos=np.array([r[3] for r in rows]))
    print(f"{len(picks)} clips x {len(TRANSFORMS)} transforms")


if __name__ == "__main__":
    main()
