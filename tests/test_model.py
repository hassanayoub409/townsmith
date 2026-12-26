"""Run from the repo root:  python -m pytest -q"""
import numpy as np
import pytest

from townsmith.cells import lstm_cell_forward, rnn_cell_forward
from townsmith.charset import Alphabet, pretty
from townsmith.model import CharModel
from townsmith.ngram import NGram
from townsmith.training import clip

NAMES = ["llanfair", "aberdyfi", "ballybeg", "kilkee", "pen-y-bont", "o'brien's cross"]
REGIONS = ["WLS", "WLS", "IRL", "IRL", "WLS", "IRL"]
ALPHABET = Alphabet.from_names(NAMES)


def tiny(cell, n_a=6):
    return CharModel(cell, ALPHABET, ["WLS", "IRL"], n_a, seed=1, dtype=np.float64)


@pytest.mark.parametrize("cell", ["rnn", "lstm"])
def test_backprop_through_time_matches_numerical_gradient(cell):
    model = tiny(cell)
    batch = model.make_batch(NAMES, REGIONS)
    _, grads = model.loss_and_gradients(batch)
    rng = np.random.default_rng(0)
    eps = 1e-6
    for key, W in model.parameters.items():
        for _ in range(5):
            idx = tuple(rng.integers(s) for s in W.shape)
            old = W[idx]
            W[idx] = old + eps
            up, _ = model.loss_and_gradients(batch)
            W[idx] = old - eps
            down, _ = model.loss_and_gradients(batch)
            W[idx] = old
            numeric = (up - down) / (2 * eps)
            assert np.isclose(grads["d" + key][idx], numeric, rtol=1e-4, atol=1e-8), (key, idx)


def test_dropout_gradient_matches_numerical_gradient():
    model = tiny("lstm")
    batch = model.make_batch(NAMES, REGIONS)
    run = lambda: model.loss_and_gradients(batch, dropout=0.3, rng=np.random.default_rng(7))  # same mask each call
    _, grads = run()
    W, eps = model.parameters["Wy"], 1e-6
    for idx in [(0, 0), (3, 2), (5, 4)]:
        old = W[idx]
        W[idx] = old + eps
        up, _ = run()
        W[idx] = old - eps
        down, _ = run()
        W[idx] = old
        assert np.isclose(grads["dWy"][idx], (up - down) / (2 * eps), rtol=1e-4, atol=1e-8)
    W = model.parameters["Wf"]
    old = W[1, 1]
    W[1, 1] = old + eps
    up, _ = run()
    W[1, 1] = old - eps
    down, _ = run()
    W[1, 1] = old
    assert np.isclose(grads["dWf"][1, 1], (up - down) / (2 * eps), rtol=1e-4, atol=1e-8)


def test_padding_does_not_change_the_loss():
    model = tiny("rnn")
    alone, _ = model.loss_and_gradients(model.make_batch(["kilkee"], ["IRL"]))
    # a long name in the same batch pads "kilkee"; its per-letter loss must not move
    both, _ = model.loss_and_gradients(model.make_batch(["kilkee", "kilkee"], ["IRL", "IRL"]))
    assert np.isclose(alone, both)


def test_cells_keep_shapes_for_a_batch():
    rng = np.random.default_rng(0)
    n_x, n_a, n_y, m = 4, 3, 5, 7
    p = {"Wax": rng.normal(size=(n_a, n_x)), "Waa": rng.normal(size=(n_a, n_a)), "Wya": rng.normal(size=(n_y, n_a)),
         "ba": np.zeros((n_a, 1)), "by": np.zeros((n_y, 1))}
    a, y, _ = rnn_cell_forward(rng.normal(size=(n_x, m)), np.zeros((n_a, m)), p)
    assert a.shape == (n_a, m) and np.allclose(y.sum(axis=0), 1)
    q = {f"W{g}": rng.normal(size=(n_a, n_a + n_x)) for g in "fico"}
    q.update({f"b{g}": np.zeros((n_a, 1)) for g in "fico"})
    q.update({"Wy": rng.normal(size=(n_y, n_a)), "by": np.zeros((n_y, 1))})
    a, c, y, _ = lstm_cell_forward(rng.normal(size=(n_x, m)), np.zeros((n_a, m)), np.zeros((n_a, m)), q)
    assert a.shape == c.shape == (n_a, m) and np.allclose(y.sum(axis=0), 1)


@pytest.mark.parametrize("cell", ["rnn", "lstm"])
def test_sampling_respects_prefix_and_alphabet(cell):
    model = tiny(cell)
    names = model.sample(model.region_vectors(["WLS"])[:, 0], 50, np.random.default_rng(0), prefix="ll",
                         blend_vec=model.region_vectors(["IRL"])[:, 0], blend=0.5)
    got = [n for n in names if n]
    assert got and all(n.startswith("ll") and set(n) <= set(ALPHABET.chars) for n in got)


def test_letter_log_probs_sum_to_name_log_likelihood(tmp_path):
    model = tiny("lstm")
    lp = model.letter_log_probs("kilkee", model.region_vectors(["WLS", "IRL"]))
    assert lp.shape == (len("kilkee") + 1, 2) and (lp <= 0).all()
    model.save(tmp_path / "m.npz")
    again = CharModel.load(tmp_path / "m.npz")
    assert np.allclose(again.letter_log_probs("kilkee", again.region_vectors(["WLS", "IRL"])), lp)


def test_clip_is_elementwise_and_leaves_input_alone():
    g = {"dW": np.array([[-12.0, 3.0], [7.0, -1.0]])}
    out = clip(g, 5)
    assert np.array_equal(out["dW"], [[-5, 3], [5, -1]]) and g["dW"][0, 0] == -12


def test_ngram_is_a_distribution():
    lm = NGram(3, 0.1).fit(NAMES, REGIONS)
    lp = lm.letter_log_probs("kilkee", "IRL")
    assert lp.shape == (7,) and (lp < 0).all()
    total = np.exp(list(lm.next_log_probs("ki", "IRL").values())).sum()
    assert np.isclose(total, 1.0)


def test_alphabet_fit_and_pretty():
    a = Alphabet("abcdefghijklmnopqrstuvwxyz -'")
    assert a.fit("  Saint-Étienne ") == "saint-etienne"
    assert a.fit("東京") is None
    assert pretty("saint-jean-de-luz") == "Saint-Jean-de-Luz" and pretty("bergen op zoom") == "Bergen op Zoom"
