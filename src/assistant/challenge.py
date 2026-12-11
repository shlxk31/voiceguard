"""
assistant/challenge.py

Text-prompted challenge-response: "say these digits".

WHY A RANDOM PROMPT, AND NOT ONLY THE ENROLLED PASSPHRASE
A fixed passphrase is the same audio every time. Anyone who has recorded the
user saying it once can replay it, and the acoustic replay detector (L2) is
the weakest layer in this system -- it was fitted on 15 pairs from one room
and does not generalise (see results/live_calibration.json). A prompt drawn
at random at the moment of the challenge cannot be inside any recording made
before that moment. Replay of pre-recorded speech is defeated by
construction, not by a classifier, which is why this is the replay defence
the high-stake path relies on.

What it does NOT defeat: an attacker with a real-time voice clone, who can
synthesise the digits on demand. That attack is L3's job, and the challenge
utterance is scored by L3 like any other.

WHY THE STATE LIVES ON THE SERVER
The earlier challenge endpoint accepted the original amount and the prior
evidence (`prior_llr`) as form fields from the browser. Any client could
therefore POST prior_llr=100 and approve itself. A pending challenge now
holds the prior evidence server-side, is bound to one user, is
single-use, and expires.
"""

from __future__ import annotations

import re
import secrets
import time
from dataclasses import dataclass, asdict
from difflib import SequenceMatcher

N_DIGITS = 5
TTL_S = 180.0
#: Every challenge digit must be heard, in order, inside a window at most this
#: many digits longer than the challenge; digits elsewhere (e.g. a passphrase)
#: are ignored. The former rule (similarity >= 0.8) also accepted one wrong or
#: missing digit, which let 1-2% of WRONG five-digit answers through
#: (tools/eval_challenge_asr.py: 78136 accepted for 18136). One stray digit is
#: still tolerated because Whisper repeats letters ("E, E, E, E, 3, 0" for 88830).
MAX_EXTRA_DIGITS = 1

_WORDS = {"zero": "0", "oh": "0", "o": "0", "one": "1", "won": "1", "two": "2",
          "to": "2", "too": "2", "three": "3", "tree": "3", "four": "4", "for": "4",
          "fore": "4", "five": "5", "six": "6", "sex": "6", "seven": "7",
          "eight": "8", "ate": "8", "nine": "9", "nein": "9",
          # Whisper often writes an isolated "eight" as a letter (tools/eval_challenge_asr.py:
          # "A A A 3 0", "H H H 3 0", "E, E, E, E, 3, 0" for 88830). The digits are not
          # secret -- they are shown to the user -- so accepting these costs no security.
          "a": "8", "h": "8", "e": "8"}
_SPOKEN = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]


def digits_in(text: str) -> str:
    """Every digit spoken in the transcript, in order ("seven 4-2" -> "742")."""
    out = []
    for tok in re.findall(r"[a-z]+|\d", (text or "").lower()):
        if tok.isdigit():
            out.append(tok)
        elif tok in _WORDS:
            out.append(_WORDS[tok])
    return "".join(out)


def _in_order_window(expected: str, heard: str) -> bool:
    """True if `expected` is a subsequence of some window of `heard` that is at
    most MAX_EXTRA_DIGITS longer than `expected`."""
    n = len(expected)
    for start in range(len(heard)):
        if heard[start] != expected[0]:
            continue
        i = 0
        for j in range(start, min(len(heard), start + n + MAX_EXTRA_DIGITS)):
            if heard[j] == expected[i]:
                i += 1
                if i == n:
                    return True
    return False


@dataclass
class PendingChallenge:
    challenge_id: str
    user_id: str
    digits: str
    prior_llr: list          # fused LLRs of the earlier utterances in this request
    created: float
    request_id: str
    rounds: int = 1          # this challenge is round N for its request

    @property
    def prompt(self) -> str:
        return " ".join(_SPOKEN[int(d)] for d in self.digits)

    def public(self) -> dict:
        """What the client may see: the prompt, never the evidence."""
        return {"challenge_id": self.challenge_id, "digits": self.digits,
                "prompt": self.prompt, "expires_in_s": TTL_S}


@dataclass
class ChallengeCheck:
    expected: str
    heard_digits: str
    ratio: float
    matched: bool

    def to_dict(self) -> dict:
        return asdict(self)


class ChallengeBook:
    """In-memory store of outstanding challenges (single process)."""

    def __init__(self):
        self._pending: dict[str, PendingChallenge] = {}

    def issue(self, user_id: str, prior_llr, request_id: str,
              rounds: int = 1) -> PendingChallenge:
        self._expire()
        # One outstanding challenge per user: a new request supersedes it.
        for k in [k for k, v in self._pending.items() if v.user_id == user_id]:
            del self._pending[k]
        c = PendingChallenge(
            challenge_id=secrets.token_urlsafe(12), user_id=user_id,
            digits="".join(secrets.choice("0123456789") for _ in range(N_DIGITS)),
            prior_llr=[float(v) for v in (prior_llr if isinstance(prior_llr, list) else [prior_llr])],
            created=time.time(),
            request_id=request_id, rounds=rounds)
        self._pending[c.challenge_id] = c
        return c

    def take(self, user_id: str, challenge_id: str | None = None) -> PendingChallenge | None:
        """Consume the user's outstanding challenge. Single use."""
        self._expire()
        if challenge_id and challenge_id in self._pending:
            c = self._pending[challenge_id]
            if c.user_id != user_id:
                return None
            return self._pending.pop(challenge_id)
        for k, v in list(self._pending.items()):
            if v.user_id == user_id:
                return self._pending.pop(k)
        return None

    def _expire(self):
        now = time.time()
        for k in [k for k, v in self._pending.items() if now - v.created > TTL_S]:
            del self._pending[k]

    @staticmethod
    def check(expected: str, transcript: str) -> ChallengeCheck:
        heard = digits_in(transcript)
        ratio = SequenceMatcher(None, expected, heard).ratio() if heard else 0.0
        return ChallengeCheck(expected, heard, ratio, _in_order_window(expected, heard))
