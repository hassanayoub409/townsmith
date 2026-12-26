"""Everything the app asks of a trained model, in plain Python: invent names, check how a name sounds,
explain it letter by letter, and look up real places."""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .charset import pretty
from .model import CharModel
from .paths import PLACES_FILE, RESULTS_FILE, weights_file
from .regions import BY_CODE, CODES

LN2 = math.log(2)


@dataclass
class RealPlace:
    region: str
    display: str
    lat: float
    lon: float
    count: int

    @property
    def map_url(self) -> str:
        return f"https://www.openstreetmap.org/?mlat={self.lat}&mlon={self.lon}#map=13/{self.lat}/{self.lon}"


@dataclass
class Invented:
    name: str                              # lower-case, as the model writes it
    display: str
    typicality: Dict[str, float]           # region -> % of real names that are LESS typical than this one
    real: List[RealPlace] = field(default_factory=list)


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


class Forge:
    def __init__(self, cell: str, models_dir: Path = None, places_file: Path = PLACES_FILE,
                 results_file: Path = RESULTS_FILE):
        models_dir = models_dir or results_file.parent
        self.model = CharModel.load(weights_file(cell, models_dir))
        self.results = json.loads(results_file.read_text())
        self.report = self.results["models"][cell]
        self.cell = cell
        self.places = pd.read_csv(places_file, keep_default_na=False)
        self.real: Dict[str, List[RealPlace]] = {}
        for r in self.places.itertuples():
            self.real.setdefault(r.name, []).append(RealPlace(r.region, r.display, r.lat, r.lon, r.count))
        self.quantiles = {c: np.array(q) for c, q in self.report["plausibility_quantiles"].items()}
        self.alphabet = self.model.alphabet

    # ------------------------------------------------------------ scoring
    def bits(self, name: str, region: str) -> np.ndarray:
        """Surprise of each letter (and of stopping), in bits, for one region."""
        return -self.model.letter_log_probs(name, self.model.region_vectors([region]))[:, 0] / LN2

    def typicality(self, name: str, region: str) -> float:
        """Percentage of real held-out names of this region that the model finds less typical than this one."""
        mean_bits = self.bits(name, region).mean()
        q = self.quantiles[region]
        return float(100 - np.interp(mean_bits, q, np.linspace(0, 100, len(q))))

    def sounds_like(self, name: str) -> Dict[str, float]:
        """Calibrated p(region | name), assuming every region is equally likely before seeing the name."""
        R = np.eye(self.model.n_regions, dtype=self.model.dtype)
        ll = self.model.letter_log_probs(name, R).sum(axis=0)
        p = softmax(ll / self.report["temperature"])
        return dict(zip(self.model.regions, p.tolist()))

    def letter_report(self, name: str, region: str, top: int = 4) -> List[dict]:
        """For every letter (and the end of the name): its surprise and what the model expected instead."""
        trace = self.model.trace(name, self.model.region_vectors([region])[:, 0])
        rows = []
        for t, (i, p) in enumerate(zip(trace["ids"], trace["probs"])):
            best = np.argsort(-p)[:top]
            rows.append({
                "pos": t, "char": self.alphabet.chars[i], "prob": float(p[i]), "bits": float(-np.log2(p[i] + 1e-12)),
                "expected": [(self.alphabet.chars[j], float(p[j])) for j in best],
            })
        return rows

    # ------------------------------------------------------------ inventing
    def invent(self, region: str, n: int = 12, temperature: float = 0.9, prefix: str = "",
               blend_region: Optional[str] = None, blend: float = 0.0, min_len: int = 4, max_len: int = 16,
               single_word: bool = False, only_new: bool = True, seed: int = 0) -> List[Invented]:
        rng = np.random.default_rng(seed)
        vec = self.model.region_vectors([region])[:, 0]
        bvec = self.model.region_vectors([blend_region])[:, 0] if blend_region and blend > 0 else None
        prefix = self.alphabet.fit(prefix) or "" if prefix else ""
        found, seen = [], set()
        for _ in range(12):                    # rejection sampling: draw, filter, repeat until we have n
            for s in self.model.sample(vec, 200, rng, temperature, prefix, max_len=24, blend_vec=bvec, blend=blend):
                if (not s or s in seen or not (min_len <= len(s) <= max_len) or s.endswith((" ", "-", "'"))
                        or (single_word and any(ch in s for ch in " -")) or (only_new and s in self.real)):
                    continue
                seen.add(s)
                regions = [region] + ([blend_region] if bvec is not None else [])
                found.append(Invented(s, pretty(s), {r: self.typicality(s, r) for r in regions},
                                      self.real.get(s, [])))
                if len(found) == n:
                    return found
        return found

    def quiz_item(self, region: str, rng: np.random.Generator):
        """Half the time a real place the model never saw (test split), half the time an invented one."""
        if rng.random() < 0.5:
            p = self.places
            pool = p[(p.split == "test") & (p.region == region) & (p.name.str.len().between(4, 18))]
            row = pool.iloc[int(rng.integers(len(pool)))]
            # shown with the same capitalisation rules as invented names, so spelling style gives nothing away
            return {"name": row["name"], "display": pretty(row["name"]), "real": True, "region": region,
                    "place": RealPlace(region, row["display"], row["lat"], row["lon"], row["count"])}
        for _ in range(20):
            got = self.invent(region, n=1, temperature=0.85, max_len=18, seed=int(rng.integers(1 << 31)))
            if got:
                g = got[0]
                return {"name": g.name, "display": g.display, "real": False, "region": region,
                        "typicality": g.typicality[region]}
        raise RuntimeError("could not invent a name")


def region_label(code: str) -> str:
    return BY_CODE[code].label


__all__ = ["Forge", "Invented", "RealPlace", "region_label", "CODES"]
