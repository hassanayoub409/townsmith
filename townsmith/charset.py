"""Characters the model reads and writes, and how raw names are cleaned to fit them.

Index 0 is the end-of-name token, written as "\\n" as in the Dinosaurus Island lab. The input at
the first time step is the all-zeros vector, so there is no separate start token.
"""
import unicodedata
from typing import Iterable, List, Optional, Sequence

EOS = "\n"
APOSTROPHES = str.maketrans({"’": "'", "‘": "'", "`": "'", "ʼ": "'", "´": "'"})

# Lower-case words that stay lower-case inside a name ("Saint-Martin-de-la-Mer", "Bergen op Zoom").
PARTICLES = {
    "de", "du", "des", "la", "le", "les", "sur", "sous", "en", "et", "lès", "di", "da", "del", "della",
    "dei", "delle", "y", "van", "der", "den", "het", "op", "aan", "am", "an", "im", "in", "bei", "ob",
    "upon", "on", "the", "under", "by", "och", "nad", "pod", "na", "w",
}


def normalise(raw: str) -> str:
    """Unicode-normalise, unify apostrophes and lower-case a name. Turkish dotted capital I needs care."""
    s = unicodedata.normalize("NFC", raw.strip().translate(APOSTROPHES))
    s = s.replace("İ", "i").lower()
    s = unicodedata.normalize("NFC", s.replace("i̇", "i"))   # "i" + combining dot left over by lower()
    return " ".join(s.split())


def strip_accents(ch: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(c))


def pretty(name: str) -> str:
    """Capitalise a lower-case name for display: 'saint-jean-de-luz' -> 'Saint-Jean-de-Luz'."""
    out, words, token = [], 0, ""
    for ch in name + " ":
        if ch in " -'":
            if token:
                keep_lower = words > 0 and token in PARTICLES
                out.append(token if keep_lower else token[0].upper() + token[1:])
                words += 1
                token = ""
            out.append(ch)
        else:
            token += ch
    return "".join(out)[:-1]


class Alphabet:
    def __init__(self, chars: str):
        assert EOS not in chars
        self.chars = EOS + "".join(sorted(set(chars)))
        self.index = {c: i for i, c in enumerate(self.chars)}

    def __len__(self) -> int:
        return len(self.chars)

    @classmethod
    def from_names(cls, names: Iterable[str]) -> "Alphabet":
        return cls("".join(sorted(set("".join(names)))))

    def encode(self, name: str) -> List[int]:
        return [self.index[c] for c in name]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.chars[i] for i in ids if i != 0)

    def fit(self, raw: str) -> Optional[str]:
        """Clean user input to this alphabet: unknown letters lose their accents, the rest are dropped.
        Returns None if nothing usable is left."""
        s = []
        for ch in normalise(raw):
            if ch in self.index and ch != EOS:
                s.append(ch)
            else:
                plain = strip_accents(ch)
                s.extend(c for c in plain if c in self.index and c != EOS)
        cleaned = " ".join("".join(s).split())
        return cleaned or None
