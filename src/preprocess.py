"""Text normalisation and a small, self-built spelling corrector.

The corrector is fitted on the training vocabulary only, so it can fix
"pasword" -> "password" or "eduraom" -> "eduroam" without any external
dictionary or pretrained model.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

# Very common English function words. They are always treated as "known"
# (never spell-corrected) and are ignored when measuring domain coverage.
STOPWORDS = {
    "a", "an", "the", "i", "me", "my", "mine", "we", "our", "you", "your", "it",
    "its", "he", "she", "they", "them", "this", "that", "these", "those", "is",
    "am", "are", "was", "were", "be", "been", "being", "do", "does", "did",
    "doing", "have", "has", "had", "can", "could", "will", "would", "shall",
    "should", "may", "might", "must", "not", "no", "yes", "to", "of", "in",
    "on", "at", "by", "for", "with", "from", "into", "onto", "about", "as",
    "and", "or", "but", "if", "so", "then", "than", "there", "here", "what",
    "which", "who", "whom", "whose", "when", "where", "why", "how", "all",
    "any", "some", "get", "got", "need", "want", "please", "help", "just",
    "also", "too", "very", "up", "out", "now", "still", "again", "anymore",
    "one", "new", "like", "use", "using", "know", "make", "let", "tell",
    "give", "find", "go", "going", "see", "keep", "after", "before", "over",
    "under", "right", "today", "tomorrow", "much", "many", "more", "most",
    "own", "same", "other", "another", "every", "each", "s", "t", "im",
}

# Spelling / wording variants mapped to one canonical token.
SYNONYMS = {
    "wi-fi": "wifi", "wi fi": "wifi", "wlan": "wifi",
    "e-mail": "email", "e-mails": "email", "emails": "email", "mails": "email",
    "pwd": "password", "passwd": "password", "pw": "password",
    "passwords": "password", "pass word": "password",
    "2fa": "mfa", "two-factor": "two factor", "multi-factor": "multi factor",
    "multifactor": "multi factor", "2-factor": "two factor",
    "log-in": "login", "log in": "login", "sign-in": "signin", "sign in": "signin",
    "set-up": "setup", "set up": "setup",
    "uni": "university", "univ": "university",
    "o365": "office", "ms": "microsoft",
    "printer": "print", "printers": "print", "printing": "print", "printed": "print",
    "vpn's": "vpn",
}

_CONTRACTIONS = [
    (r"won't", "will not"), (r"can't", "can not"), (r"cannot", "can not"),
    (r"n't", " not"), (r"'re", " are"), (r"'m", " am"), (r"'ve", " have"),
    (r"'ll", " will"), (r"'d", " would"), (r"'s", ""),
]

_URL = re.compile(r"https?://\S+|www\.\S+")
_NON_ALNUM = re.compile(r"[^a-z0-9\s-]")
_MULTI_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lower-case, strip accents/URLs/punctuation, expand contractions, unify synonyms."""
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    text = text.lower().replace("\u2019", "'")
    text = _URL.sub(" url ", text)
    for pat, rep in _CONTRACTIONS:
        text = re.sub(pat, rep, text)
    # multi-word synonyms first (before punctuation removal for hyphenated ones)
    for src, dst in sorted(SYNONYMS.items(), key=lambda kv: -len(kv[0])):
        if " " in src or "-" in src or "'" in src:
            text = re.sub(rf"\b{re.escape(src)}\b", dst, text)
    text = _NON_ALNUM.sub(" ", text)
    text = text.replace("-", " ")
    tokens = [SYNONYMS.get(tok, tok) for tok in text.split()]
    return _MULTI_SPACE.sub(" ", " ".join(tokens)).strip()


def damerau_levenshtein(a: str, b: str, max_dist: int = 3) -> int:
    """Optimal-string-alignment distance (insert, delete, substitute, swap)."""
    if abs(len(a) - len(b)) > max_dist:
        return max_dist + 1
    prev2 = None
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if (prev2 is not None and i > 1 and j > 1
                    and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]):
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        prev2, prev = prev, cur
    return prev[-1]


class SpellCorrector:
    """Corrects out-of-vocabulary tokens to the closest frequent training word."""

    def __init__(self) -> None:
        self.freq: Counter = Counter()

    def fit(self, texts) -> "SpellCorrector":
        for t in texts:
            self.freq.update(normalize(t).split())
        return self

    @property
    def vocab(self) -> set:
        return set(self.freq) | STOPWORDS

    @staticmethod
    def _allowed_distance(word: str) -> int:
        if len(word) <= 3:
            return 0          # too short to correct safely ("fee" -> "free")
        if len(word) <= 5:
            return 1
        return 2

    def correct_token(self, word: str) -> str:
        if word in self.vocab or word.isdigit():
            return word
        max_d = self._allowed_distance(word)
        if max_d == 0:
            return word
        best, best_key = word, None
        for cand, f in self.freq.items():
            if len(cand) < 3 or abs(len(cand) - len(word)) > max_d:
                continue
            d = damerau_levenshtein(word, cand, max_d)
            if d <= max_d:
                key = (d, -f, cand)          # closest first, then most frequent
                if best_key is None or key < best_key:
                    best, best_key = cand, key
        return best

    def correct(self, text: str) -> str:
        return " ".join(self.correct_token(t) for t in normalize(text).split())


def content_tokens(text: str) -> list[str]:
    return [t for t in text.split() if t not in STOPWORDS]
