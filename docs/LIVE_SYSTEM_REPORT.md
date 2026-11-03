# Live Voice Authentication — Engineering Report

This document describes how the live enrolment and authentication system works,
why each decision rule exists, how it was evaluated, and what it can and cannot
claim. Every number here is produced by a script in this repository and can be
regenerated (see "Reproduce").

---

## 1. What was there, and what was wrong with it

The project already had four evidence layers and a cost-derived policy:

| Layer | Model | State before this work |
|---|---|---|
| L1 Voiceprint | ECAPA-TDNN cosine to an enrolment centroid | Calibrated on studio audio only; embedded silence and room noise with the speech |
| L2 Liveness | Logistic regression on MFCC/spectral features | Fitted on 15 pairs from one session; short clips were zero-padded, which alone forced every 4 s enrolment clip to P(playback) = 0.000 |
| L3 Anti-spoofing | AASIST-L, domain-adapted checkpoint | Calibrator had been fitted on the *original* checkpoint's scores; only the first 4.04 s of a clip was ever examined |
| L4 Context | Prompt Guard + LLM features + history | Unchanged by this work (requires a Groq key; degrades gracefully) |
| L5 Policy | Weakest-link fusion of LLRs vs a stake-derived threshold | Unchanged at its core; but DENY meant both "attack" and "not convinced" |

Measured on the project's own browser recordings (`data/captures`), the
consequences were:

* genuine live users were denied for reasons that had nothing to do with them
  (L2 scored genuine speech from other sessions at P(playback) 0.8–0.94);
* 18 attempts in the archive were **bit-identical re-submissions** of earlier
  recordings — the literal replay attack — and nothing detected them;
* enrolment accepted anything, including the same clip twice (it happened);
* any client could approve a challenge by posting `prior_llr=100`;
* anyone who typed a user id could press Reset and enrol their own voice;
* voiceprints were stored as plaintext JSON and every clip was archived forever.

## 2. Architecture (what runs, in order)

```
browser mic (webm/opus, DSP off) ──► /api/authorize
  decode (PyAV, 16 kHz mono) + SHA-256 of the PCM
  L0 integrity ── speech duration (energy VAD), SNR, clipping, level,
                  sample rate, digital dropouts, background discontinuity
  replay fingerprint ── identical PCM, or embedding cosine ≥ 0.985, against
                        every previous attempt and enrolment clip (encrypted)
  L1 ECAPA-TDNN on speech frames only ──► cosine to the encrypted template
  L2 liveness (only on clips ≥ 5.5 s, its validated domain)
  L3 AASIST-L over every 4.04 s window, averaged
  ASR (local faster-whisper) ──► amount ──► L4 context ──► stake
  calibration: each raw score ──► log-likelihood ratio (models/calibrators_live.json)
  risk/assessment.py ──► one of five verdicts, with the ordered rules that fired
  audit: auth_attempts + security_events tables
```

All audio processing lives in one module, `src/auth/signal.py`. The
calibration tool and the evaluation import the same functions, so the
calibrators are valid for exactly the computation the app performs.

## 3. The decision engine

Five verdicts, decided by explicit rules evaluated in this order
(`src/risk/assessment.py`). The first rule that fires decides.

| Rule | Condition | Verdict | Why it exists |
|---|---|---|---|
| R1 replay | this exact recording was presented before | SUSPICIOUS ACTIVITY | A genuine utterance is never identical to a previous one (closest distinct pair in the archive: cosine 0.93; re-submissions: 1.000). |
| R0 quality | integrity layer says unusable | INSUFFICIENT AUDIO QUALITY | No layer's output means anything on 0.5 s of speech or a clipped signal. Asking again is cheap; calling it an attack would be wrong. |
| R2 challenge | random digits not spoken | REJECTED | The challenge is a second, independent factor. |
| R3–R5 gates | L3 / L2 / L4 LLR ≤ −2.3 | SUSPICIOUS ACTIVITY | Attack evidence must not depend on the stake: a deepfake asking to switch off a light is still a deepfake. Evaluated **before** identity, so a high voice match can never override it. |
| R6 identity | L1 LLR ≤ −2.3 | REJECTED | Clear evidence the voice is someone else. |
| R7 allow | weakest-link LLR ≥ τ_allow(stake), no integrity flags | AUTHENTICATED | The original Bayes-risk policy. |
| R8 deny | LLR < τ_deny(stake) **and** < 0 | REJECTED / SUSPICIOUS | Deny only when the evidence actually favours an attack. Previously a genuine user at LLR +0.5 was denied at Rs.75,000 because τ_deny is positive there. |
| R9 re-record | identity uncertain and recording degraded | INSUFFICIENT AUDIO QUALITY | Uncertainty caused by the recording is fixed by a better recording, not by a challenge. |
| R10 more evidence | otherwise | ADDITIONAL VERIFICATION REQUIRED | Issues a random 5-digit spoken challenge (max 2 rounds); evidence accumulates as a sum of LLRs. After 2 rounds, a non-voice factor is required. |

**Where the numbers come from.**
τ_allow and τ_deny are derived from costs in `risk/policy.py` (Kinnunen et al.,
Odyssey 2018). The gate level −2.3 is 10:1 odds; how often each layer can reach
it is decided by its calibration, not by this file. Section 5 shows the
measured false-alarm rate of each gate on held-out genuine speech. No weight
is hand-assigned: a layer that is unreliable on live audio (L2) gets flat
calibrated LLRs, so it has little influence.

**Adaptive security, no user setting.** The bar is set by the stake of what
was *said* (an amount heard by ASR, or the consequence of the action), never by
a control the user picks. The amount dropdown in `demo_app` has been removed.

**Why a random digit challenge.** A fixed passphrase is the same audio every
time and can be replayed; the acoustic replay detector (L2) does not generalise
beyond its training session. Digits drawn at the moment of the challenge cannot
be inside any earlier recording, so pre-recorded replay is defeated by
construction. A real-time voice clone is not defeated by this — that is L3's
job, and the challenge utterance is scored by L3 too. The pending challenge's
stake and prior evidence are held server-side, bound to the user, single-use,
and expire after 3 minutes.

## 4. Enrolment

`src/auth/service.py`. Each clip passes: decode → integrity → duplicate/replay
check → synthetic gate → speaker consistency (leave-one-out cosine; the worst
outlier is removed while its calibrated LLR says "different speaker"). At least
3 accepted clips and 4 s of speech are required, otherwise nothing is saved and
the user is told exactly which clips failed and why.

Re-enrolment: clips that match the existing voiceprint (L1 LLR > 0) are added
to it, so the template grows across microphones and rooms instead of the system
becoming stricter as conditions drift. Clips that do not match are refused
unless the account produced an AUTHENTICATED verification in the last
10 minutes; Reset requires the same.

Storage: the template and every accepted clip's embedding are encrypted with
Fernet (AES-128 + HMAC) under a key outside the database
(`$VOICEGUARD_TEMPLATE_KEY` or `data/.template_key`, mode 0600). Existing
plaintext voiceprints are migrated automatically. Raw audio is no longer
archived unless `VOICEGUARD_ARCHIVE=1`.

## 5. Results

RESULTS_PLACEHOLDER

## 6. Reproduce

```bash
.venv/bin/pip install -r requirements.txt
.venv/bin/python tools/fit_live_calibrators.py      # refit calibrators (~10 min)
.venv/bin/python tests/eval_live_system.py          # scenario evaluation (~10 min)
.venv/bin/python -m pytest tests/test_live_api.py -s   # HTTP tests (~3 min)
```

## 7. Demo procedure

```bash
.venv/bin/uvicorn src.api.secure_voice_app:app --port 8901   # full system
open http://127.0.0.1:8901
```

1. **Account** — type a new user id, Sign in.
2. **Enrolment** — press *Record clip* 3–4 times (speak a different sentence
   each time, normal voice, ~4 s), then *Enrol*. The status line lists any clip
   that was refused and why. Try recording one clip in silence to show it is
   rejected.
3. **Genuine request** — *Speak*: "turn off the living room lights" (low stake)
   → AUTHENTICATED. Then "transfer ten thousand rupees to my savings"
   (high stake) → ADDITIONAL VERIFICATION REQUIRED with five digits on screen;
   press *Answer challenge* and read them.
4. **Replay** — upload a file you already submitted (or one of the enrolment
   clips) → SUSPICIOUS ACTIVITY, rule R1, whatever the voice match.
5. **Deepfake** — upload `data/raw/asvspoof2019_la/ASVspoof2019_LA_eval/flac/LA_E_8339197.flac`
   to an account enrolled from that speaker (`demo_two_layer.py --scenario spoof`
   shows the studio version).
6. **Impostor** — a second person speaks → not authenticated.
7. **Bad audio** — cover the mic or speak for half a second →
   INSUFFICIENT AUDIO QUALITY, not an attack.
8. **Takeover attempt** — a second person presses *Reset* → refused.

`GET /api/history` returns the signed-in user's attempts (every layer's raw
score and LLR, the rules that fired) and security events.
