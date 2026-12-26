"""The app-facing layer, on a tiny untrained model so the tests don't need the real weights."""
import csv
import gzip
import json

import numpy as np
import pytest

from townsmith.charset import Alphabet, pretty
from townsmith.forge import Forge
from townsmith.model import CharModel

ROWS = [("WLS", "llanfair"), ("WLS", "aberdyfi"), ("WLS", "penrhyn"), ("IRL", "ballybeg"), ("IRL", "kilkee"),
        ("IRL", "dunmore")]


@pytest.fixture()
def forge(tmp_path):
    alphabet = Alphabet.from_names([n for _, n in ROWS] + ["abcdefghijklmnopqrstuvwxyz -'"])
    model = CharModel("rnn", alphabet, ["WLS", "IRL"], 8, seed=0)
    model.save(tmp_path / "rnn.npz")
    places = tmp_path / "places.csv.gz"
    with gzip.open(places, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["region", "split", "name", "display", "lat", "lon", "count"])
        for region, name in ROWS:
            w.writerow([region, "test", name, name.title(), 52.0, -4.0, 1])
    quantiles = np.linspace(3, 7, 101).tolist()
    results = {"models": {"rnn": {"temperature": 1.5, "plausibility_quantiles": {"WLS": quantiles, "IRL": quantiles}}}}
    (tmp_path / "results.json").write_text(json.dumps(results))
    return Forge("rnn", tmp_path, places, tmp_path / "results.json")


def test_sounds_like_is_a_distribution_over_regions(forge):
    p = forge.sounds_like("kilkee")
    assert set(p) == {"WLS", "IRL"} and np.isclose(sum(p.values()), 1)


def test_letter_report_covers_every_letter_and_the_end(forge):
    rows = forge.letter_report("dunmore", "IRL")
    assert "".join(r["char"] for r in rows) == "dunmore\n"
    assert all(0 < r["prob"] <= 1 and r["bits"] >= 0 and len(r["expected"]) == 4 for r in rows)


def test_invent_respects_every_constraint(forge):
    got = forge.invent("WLS", n=5, temperature=1.0, prefix="Ab", blend_region="IRL", blend=0.3,
                       min_len=3, max_len=20, single_word=True, only_new=True, seed=1)
    for item in got:
        assert item.name.startswith("ab") and 3 <= len(item.name) <= 20
        assert " " not in item.name and "-" not in item.name
        assert item.name not in forge.real and set(item.typicality) == {"WLS", "IRL"}
        assert all(0 <= v <= 100 for v in item.typicality.values())


def test_real_places_are_found(forge):
    assert forge.real["kilkee"][0].region == "IRL"
    assert "openstreetmap.org" in forge.real["kilkee"][0].map_url


def test_quiz_items_hide_the_answer_in_their_spelling(forge):
    rng = np.random.default_rng(0)
    items = [forge.quiz_item("WLS", rng) for _ in range(20)]
    assert {i["real"] for i in items} == {True, False}
    assert all(i["display"] == pretty(i["name"]) for i in items)   # same formatting for real and invented
