"""
research_audit/scripts/enrolment_experiment.py

Experiment 3: does a larger enrolment improve ECAPA-TDNN speaker
verification -- measured on BOTH genuine and impostor trials -- and is the
effect due to the number of clips or to the amount of speech?

Data: ASVspoof 2019 LA eval partition, bona fide only.
  * enrolment pool: the official enrolment lists
    (ASVspoof2019.LA.asv.eval.{female,male}.trn.txt; 11 or 19 utterances
    per speaker, disjoint from the trial utterances by protocol)
  * trials: the exact target / non-target trials already used by the fusion
    experiment (results/cache/fusion_eval_clean.npz), 600 + 600, 48 speakers
ECAPA is the app's own embedding (src/auth/signal.py: speech frames only,
L2-normalised); the template is the normalised mean of the enrolment
embeddings, exactly as src/auth/service.py builds it. No model is trained and
no threshold is fitted, so this experiment has no train/test split to leak.

    nice -n 10 .venv/bin/python research_audit/scripts/enrolment_experiment.py

Writes results/cache/audit_enrol_embeddings.npz (gitignored, embeddings).
The analysis is done by research_audit/scripts/audit_analysis.py.
"""

import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(2)

from src.auth import signal  # noqa: E402
from src.detector.integrity import analyse  # noqa: E402

LA = ROOT / "data" / "raw" / "asvspoof2019_la"
PROTO = LA / "ASVspoof2019_LA_asv_protocols"
FLAC = LA / "ASVspoof2019_LA_eval" / "flac"
OUT = ROOT / "results" / "cache" / "audit_enrol_embeddings.npz"


def main():
    T = np.load(ROOT / "results" / "cache" / "fusion_eval_clean.npz")
    keep = np.isin(T["kind"], ["target", "nontarget"])
    speakers = sorted(set(T["speaker"][keep]))
    enrol = {}
    for g in ("female", "male"):
        for line in open(PROTO / f"ASVspoof2019.LA.asv.eval.{g}.trn.txt"):
            spk, utts = line.split()
            if spk in speakers:
                enrol[spk] = utts.split(",")
    test_utts = sorted(set(T["utt"][keep]))
    enrol_utts = sorted({u for v in enrol.values() for u in v})
    assert not set(test_utts) & set(enrol_utts), "enrolment and trial utterances overlap"
    todo = enrol_utts + test_utts
    print(f"{len(speakers)} speakers, {len(enrol_utts)} enrolment utts, {len(test_utts)} trial utts", flush=True)

    E, sp, t0 = [], [], time.time()
    for i, u in enumerate(todo):
        x = sf.read(FLAC / f"{u}.flac")[0].astype(np.float32)
        E.append(signal.embed(x))
        sp.append(analyse(x).speech_s)
        if i % 200 == 0:
            print(f"  {i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    np.savez(OUT, utt=np.array(todo), emb=np.array(E, dtype=np.float32), speech_s=np.array(sp),
             is_enrol=np.array([u in set(enrol_utts) for u in todo]),
             enrol_spk=np.array(list(enrol.keys())),
             enrol_lists=np.array([",".join(enrol[s]) for s in enrol]))
    print(f"wrote {OUT.relative_to(ROOT)} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
