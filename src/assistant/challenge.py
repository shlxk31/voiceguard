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
holds the stake and prior evidence server-side, is bound to one user, is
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
#: Fraction of the digit string that must be recognised in order. 0.8 on five
#: digits tolerates one ASR substitution; the chance that an arbitrary
#: pre-recorded utterance contains a matching sequence is negligible.
MATCH_RATIO = 0.8

_WORDS = {"zero": "0", "oh": "0", "o": "0", "one": "1", "won": "1", "two": "2",
          "to": "2", "too": "2", "three": "3", "tree": "3", "four": "4", "for": "4",
          "fore": "4", "five": "5", "six": "6", "sex": "6", "seven": "7",
          "eight": "8", "ate": "8", "nine": "9", "nein": "9"}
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


@dataclass
class PendingChallenge:
    challenge_id: str
    user_id: str
    digits: str
    stake: float
    prior_llr: float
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

    def issue(self, user_id: str, stake: float, prior_llr: float,
              request_id: str, rounds: int = 1) -> PendingChallenge:
        self._expire()
        # One outstanding challenge per user: a new request supersedes it.
        for k in [k for k, v in self._pending.items() if v.user_id == user_id]:
            del self._pending[k]
        c = PendingChallenge(
            challenge_id=secrets.token_urlsafe(12), user_id=user_id,
            digits="".join(secrets.choice("0123456789") for _ in range(N_DIGITS)),
            stake=float(stake), prior_llr=float(prior_llr), created=time.time(),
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
        return ChallengeCheck(expected, heard, ratio, ratio >= MATCH_RATIO)
