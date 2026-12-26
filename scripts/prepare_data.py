"""Download GeoNames country dumps and build data/places.csv.gz.

    python scripts/prepare_data.py                 # downloads to ~/.cache/townsmith (about 300 MB of zips)
    python scripts/prepare_data.py --cache DIR     # reuse dumps you already have (DIR/GB.zip or DIR/GB.txt)

Keeps populated places (GeoNames feature class "P") whose names use letters, spaces, hyphens and
apostrophes only, are 3-24 characters and at most three words long. Duplicates within a region are
merged, each region is capped at --cap names, and every region is split 90/5/5 into train/val/test.
"""
import argparse
import csv
import gzip
import io
import random
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from townsmith.charset import normalise          # noqa: E402
from townsmith.paths import PLACES_FILE          # noqa: E402
from townsmith.regions import REGIONS            # noqa: E402

URL = "https://download.geonames.org/export/dump/{}.zip"
csv.field_size_limit(10_000_000)

# Words that mark a farm, estate or housing development rather than a settlement name.
GENERIC = {"azienda", "agricola", "urbanización", "urbanizacion", "mahallesi", "mahalle", "siedlung", "camping",
           "lotissement", "residence", "résidence", "colonia", "caravan", "park", "estate", "industrial",
           "polígono", "poligono", "station", "farm", "farms", "tanyák", "tanya", "osiedle", "kolonia"}
MIN_CHAR_COUNT = 50   # a letter must appear this often in the whole corpus to join the alphabet


def read_dump(country: str, cache: Path):
    txt, zipped = cache / f"{country}.txt", cache / f"{country}.zip"
    if not txt.exists():
        if not zipped.exists():
            print(f"  downloading {URL.format(country)}")
            cache.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(URL.format(country), zipped)
        with zipfile.ZipFile(zipped) as z:
            raw = z.read(f"{country}.txt").decode("utf-8")
    else:
        raw = txt.read_text(encoding="utf-8")
    yield from csv.reader(io.StringIO(raw), delimiter="\t", quoting=csv.QUOTE_NONE)


def acceptable(name: str) -> bool:
    words = name.replace("-", " ").split()
    return (3 <= len(name) <= 24 and len(words) <= 3
            and all(ch.isalpha() or ch in " -'" for ch in name)
            and not name.startswith(("-", "'")) and not name.endswith(("-", "'"))
            and "--" not in name and not GENERIC.intersection(words))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "townsmith")
    ap.add_argument("--cap", type=int, default=12000)
    ap.add_argument("--out", type=Path, default=PLACES_FILE)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    per_region = {}
    for region in REGIONS:
        print(f"{region.name}")
        seen = {}
        for row in read_dump(region.country, args.cache):
            if row[6] != "P" or (region.admin1 and row[10] != region.admin1):
                continue
            display = " ".join(row[1].split())
            key = normalise(display)
            if not acceptable(key):
                continue
            if key in seen:
                seen[key][4] += 1
            else:   # display name, key, lat, lon, how many places share the name
                seen[key] = [display, key, float(row[4]), float(row[5]), 1]
        per_region[region.code] = list(seen.values())

    counts = Counter(ch for rows in per_region.values() for r in rows for ch in r[1])
    alphabet = {ch for ch, n in counts.items() if n >= MIN_CHAR_COUNT}
    rng = random.Random(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["region", "split", "name", "display", "lat", "lon", "count"])
        for code, rows in per_region.items():
            rows = sorted(r for r in rows if set(r[1]) <= alphabet)
            rng.shuffle(rows)
            rows = rows[:args.cap]
            n = len(rows)
            for i, (display, key, lat, lon, cnt) in enumerate(rows):
                split = "train" if i < 0.9 * n else ("val" if i < 0.95 * n else "test")
                w.writerow([code, split, key, display, f"{lat:.4f}", f"{lon:.4f}", cnt])
            print(f"  {code}: {n} names")
    print(f"alphabet ({len(alphabet)}): {''.join(sorted(alphabet))!r}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
