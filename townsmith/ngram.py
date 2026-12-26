"""Count-based baseline: a region-conditioned character n-gram model.

p_n(c | context) = (count(context, c) + k * V * p_{n-1}(c | shorter context)) / (count(context) + k * V)
i.e. add-k smoothing that backs off to the next-shorter context instead of to a flat distribution.
"""
from collections import Counter, defaultdict
from typing import Dict, Sequence

import numpy as np

from .charset import EOS

START = "^"


class NGram:
    def __init__(self, n: int = 3, k: float = 0.1):
        self.n, self.k = n, k

    def fit(self, names: Sequence[str], regions: Sequence[str]) -> "NGram":
        self.vocab = sorted(set("".join(names)) | {EOS})
        self.counts = defaultdict(lambda: defaultdict(Counter))   # region -> context -> next char
        for name, region in zip(names, regions):
            s = START * (self.n - 1) + name + EOS
            for i in range(self.n - 1, len(s)):
                for order in range(self.n):                     # contexts of length 0 .. n-1
                    self.counts[region][s[i - order:i]][s[i]] += 1
        return self

    def _prob(self, region: str, context: str, ch: str) -> float:
        V = len(self.vocab)
        p = 1.0 / V
        table = self.counts[region]
        for order in range(len(context) + 1):
            ctx = context[len(context) - order:] if order else ""
            seen = table.get(ctx)
            total = sum(seen.values()) if seen else 0
            p = ((seen[ch] if seen else 0) + self.k * V * p) / (total + self.k * V)
        return p

    def _context(self, prefix: str) -> str:
        return (START * (self.n - 1) + prefix)[-(self.n - 1):] if self.n > 1 else ""

    def letter_log_probs(self, name: str, region: str) -> np.ndarray:
        s = name + EOS
        return np.log([self._prob(region, self._context(s[:i]), s[i]) for i in range(len(s))])

    def next_log_probs(self, prefix: str, region: str) -> Dict[str, float]:
        ctx = self._context(prefix)
        return {c: float(np.log(self._prob(region, ctx, c))) for c in self.vocab}

    def sample(self, region: str, rng: np.random.Generator, max_len: int = 24):
        """Draw one name letter by letter, or None if it runs past max_len."""
        name = ""
        while len(name) <= max_len:
            logp = self.next_log_probs(name, region)
            chars = list(logp)
            p = np.exp(np.array([logp[c] for c in chars]))
            ch = chars[rng.choice(len(chars), p=p / p.sum())]
            if ch == EOS:
                return name or None
            name += ch
        return None
