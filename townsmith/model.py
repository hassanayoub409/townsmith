"""A character-level language model of place names, conditioned on the region.

At every time step the input x<t> is the previous letter (one-hot; all zeros at t = 0, as in the
Dinosaurus Island lab) stacked on top of a region vector (one-hot for "sounds Welsh"). The output
y<t> is a probability for each next letter, or for the end of the name ("\\n").
Training is backpropagation through time over padded batches; the padding is masked out of the loss.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from .cells import lstm_cell_backward, lstm_cell_forward, rnn_cell_backward, rnn_cell_forward, softmax
from .charset import Alphabet

PARAM_KEYS = {
    "rnn": ["Wax", "Waa", "Wya", "ba", "by"],
    "lstm": ["Wf", "bf", "Wi", "bi", "Wc", "bc", "Wo", "bo", "Wy", "by"],
}


@dataclass
class Batch:
    X: np.ndarray      # (T, n_x, m) inputs
    Y: np.ndarray      # (T, m) index of the correct next letter
    mask: np.ndarray   # (T, m) 1 where Y is part of a name (including its end token), 0 for padding


class CharModel:
    def __init__(self, cell: str, alphabet: Alphabet, regions: Sequence[str], n_a: int,
                 parameters: Optional[Dict[str, np.ndarray]] = None, seed: int = 0, dtype=np.float32):
        assert cell in PARAM_KEYS
        self.cell, self.alphabet, self.regions, self.n_a = cell, alphabet, list(regions), n_a
        self.n_chars, self.n_regions = len(alphabet), len(regions)
        self.n_x, self.n_y = self.n_chars + self.n_regions, self.n_chars
        self.parameters = parameters if parameters is not None else self._init(seed, dtype)

    # ------------------------------------------------------------ setup
    def _init(self, seed, dtype):
        rng = np.random.default_rng(seed)
        n_a, n_x, n_y = self.n_a, self.n_x, self.n_y
        glorot = lambda rows, cols: rng.normal(0, np.sqrt(1.0 / cols), (rows, cols))
        if self.cell == "rnn":
            p = {"Wax": glorot(n_a, n_x), "Waa": glorot(n_a, n_a), "Wya": glorot(n_y, n_a),
                 "ba": np.zeros((n_a, 1)), "by": np.zeros((n_y, 1))}
        else:
            p = {}
            for g in "fico":
                p["W" + g] = glorot(n_a, n_a + n_x)
                p["b" + g] = np.zeros((n_a, 1))
            p["bf"] += 1.0   # start with the forget gate open, a standard LSTM trick
            p["Wy"], p["by"] = glorot(n_y, n_a), np.zeros((n_y, 1))
        return {k: v.astype(dtype) for k, v in p.items()}

    @property
    def n_params(self) -> int:
        return int(sum(v.size for v in self.parameters.values()))

    @property
    def dtype(self):
        return self.parameters["by"].dtype

    def region_vectors(self, codes: Sequence[str]) -> np.ndarray:
        """One-hot region columns, shape (n_regions, m)."""
        R = np.zeros((self.n_regions, len(codes)), self.dtype)
        R[[self.regions.index(c) for c in codes], np.arange(len(codes))] = 1
        return R

    # ------------------------------------------------------------ training
    def make_batch(self, names: Sequence[str], region_codes: Sequence[str]) -> Batch:
        m = len(names)
        T = max(len(n) for n in names) + 1
        X = np.zeros((T, self.n_x, m), self.dtype)
        Y = np.zeros((T, m), np.int64)                   # 0 is the end-of-name token
        mask = np.zeros((T, m), self.dtype)
        X[:, self.n_chars:, :] = self.region_vectors(region_codes)[None]
        for j, name in enumerate(names):
            ids = self.alphabet.encode(name)
            X[np.arange(1, len(ids) + 1), ids, j] = 1    # letter t-1 is the input at step t
            Y[:len(ids), j] = ids
            mask[:len(ids) + 1, j] = 1
        return Batch(X, Y, mask)

    def loss_and_gradients(self, batch: Batch, gradients: bool = True, dropout: float = 0.0,
                           rng: Optional[np.random.Generator] = None):
        """Mean cross-entropy per letter, and its gradient for every parameter (backprop through time).
        dropout > 0 randomly zeroes that share of hidden units on their way to the output layer (training
        only); the recurrent path a<t-1> -> a<t> is left intact."""
        P, lstm = self.parameters, self.cell == "lstm"
        Wy, by = (P["Wy"], P["by"]) if lstm else (P["Wya"], P["by"])
        T, _, m = batch.X.shape
        cols = np.arange(m)
        n_tokens = batch.mask.sum()
        a = np.zeros((self.n_a, m), self.dtype)
        c = np.zeros_like(a)
        caches, preds, drops, loss = [], [], [], 0.0
        for t in range(T):
            if lstm:
                a, c, y, cache = lstm_cell_forward(batch.X[t], a, c, P)
            else:
                a, y, cache = rnn_cell_forward(batch.X[t], a, P)
            if dropout > 0:                      # inverted dropout: rescale so no change is needed at test time
                keep = ((rng.random(a.shape) >= dropout) / (1 - dropout)).astype(self.dtype)
                y = softmax(Wy @ (a * keep) + by)
                drops.append(keep)
            loss -= float((np.log(y[batch.Y[t], cols] + 1e-12) * batch.mask[t]).sum())
            if gradients:
                caches.append(cache)
                preds.append(y)
        if not gradients:
            return float(loss / n_tokens), None

        grads = {"d" + k: np.zeros_like(v) for k, v in P.items()}
        dWy, dby = ("dWy", "dby") if lstm else ("dWya", "dby")
        da_next = np.zeros((self.n_a, m), self.dtype)
        dc_next = np.zeros_like(da_next)
        for t in reversed(range(T)):
            y, yt, w = preds[t], batch.Y[t], batch.mask[t]
            dz = y.copy()
            dz[yt, cols] -= 1                              # softmax + cross-entropy gradient
            dz *= w / n_tokens
            a_t = caches[t][0] * drops[t] if dropout > 0 else caches[t][0]
            grads[dWy] += dz @ a_t.T
            grads[dby] += dz.sum(axis=1, keepdims=True)
            da_out = Wy.T @ dz
            da = (da_out * drops[t] if dropout > 0 else da_out) + da_next
            if lstm:
                g = lstm_cell_backward(da, dc_next, caches[t])
                da_next, dc_next = g["da_prev"], g["dc_prev"]
            else:
                g = rnn_cell_backward(da, caches[t])
                da_next = g["da_prev"]
            for k in grads:
                if k in g and k not in (dWy, dby):
                    grads[k] += g[k]
        return float(loss / n_tokens), grads

    # ------------------------------------------------------------ inference
    def start(self, region_vecs: np.ndarray):
        m = region_vecs.shape[1]
        zeros = np.zeros((self.n_a, m), self.dtype)
        return {"a": zeros, "c": zeros.copy(), "r": region_vecs.astype(self.dtype)}

    def step(self, state, char_ids: Optional[np.ndarray]):
        """Feed one letter per stream (None = the empty first input). Returns next-letter probabilities
        (n_chars, m), the new state and, for the LSTM, the gate activations."""
        m = state["r"].shape[1]
        xt = np.zeros((self.n_x, m), self.dtype)
        if char_ids is not None:
            xt[np.asarray(char_ids), np.arange(m)] = 1
        xt[self.n_chars:] = state["r"]
        if self.cell == "lstm":
            a, c, y, cache = lstm_cell_forward(xt, state["a"], state["c"], self.parameters)
            gates = {"forget": cache[4], "update": cache[5], "output": cache[7], "memory": c}
        else:
            a, y, _ = rnn_cell_forward(xt, state["a"], self.parameters)
            c, gates = state["c"], {}
        return y, {"a": a, "c": c, "r": state["r"]}, gates

    def letter_log_probs(self, name: str, region_vecs: np.ndarray) -> np.ndarray:
        """log p(each letter of name, then the end token), shape (len(name) + 1, m), one column per region vector."""
        ids = self.alphabet.encode(name) + [0]
        m = region_vecs.shape[1]
        state, prev, out = self.start(region_vecs), None, []
        for i in ids:
            y, state, _ = self.step(state, prev)
            out.append(np.log(y[i] + 1e-12))
            prev = np.full(m, i)
        return np.array(out)

    def trace(self, name: str, region_vec: np.ndarray):
        """Run one name through the network and keep everything: next-letter distributions,
        hidden states and (LSTM) gates at every step."""
        ids = self.alphabet.encode(name) + [0]
        state, prev = self.start(region_vec.reshape(-1, 1)), None
        probs, hidden, gates = [], [], []
        for i in ids:
            y, state, g = self.step(state, prev)
            probs.append(y[:, 0])
            hidden.append(state["a"][:, 0])
            gates.append({k: v[:, 0] for k, v in g.items()})
            prev = np.array([i])
        return {"ids": ids, "probs": np.array(probs), "hidden": np.array(hidden), "gates": gates}

    def sample(self, region_vec: np.ndarray, n: int, rng: np.random.Generator, temperature: float = 1.0,
               prefix: str = "", max_len: int = 24, blend_vec: Optional[np.ndarray] = None,
               blend: float = 0.0) -> List[Optional[str]]:
        """Draw n names in parallel. With blend_vec, the next-letter distribution is a product of the
        two regions' distributions, p ~ pA^(1-blend) * pB^blend: a name has to sound plausible to both."""
        streams = [region_vec.reshape(-1, 1)] * n
        if blend_vec is not None and blend > 0:
            streams += [blend_vec.reshape(-1, 1)] * n
        state = self.start(np.hstack(streams))
        forced = self.alphabet.encode(prefix)
        out = np.zeros((max_len + 1, n), np.int64)
        done = np.zeros(n, bool)
        length = np.full(n, max_len + 1)
        prev = None
        for t in range(max_len + 1):
            y, state, _ = self.step(state, prev)
            logp = np.log(y + 1e-12)
            if logp.shape[1] > n:
                logp = (1 - blend) * logp[:, :n] + blend * logp[:, n:]
            if t < len(forced):
                nxt = np.full(n, forced[t])
            else:
                p = softmax(logp / max(temperature, 1e-3))
                u = rng.random(n)
                nxt = np.minimum((p.cumsum(axis=0) < u).sum(axis=0), self.n_chars - 1)
            nxt = np.where(done, 0, nxt)
            out[t] = nxt
            newly = (nxt == 0) & ~done
            length[newly] = t
            done |= nxt == 0
            if done.all():
                break
            prev = np.tile(nxt, len(streams) // n)
        return [self.alphabet.decode(out[:length[j], j]) if done[j] and length[j] > 0 else None
                for j in range(n)]

    # ------------------------------------------------------------ persistence
    def save(self, path: Path):
        np.savez_compressed(path, cell=self.cell, n_a=self.n_a, alphabet=self.alphabet.chars[1:],
                            regions=np.array(self.regions), **self.parameters)

    @classmethod
    def load(cls, path: Path) -> "CharModel":
        z = np.load(path, allow_pickle=False)
        cell = str(z["cell"])
        return cls(cell, Alphabet(str(z["alphabet"])), [str(r) for r in z["regions"]], int(z["n_a"]),
                   parameters={k: z[k] for k in PARAM_KEYS[cell]})
