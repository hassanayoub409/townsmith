"""Optimisation and evaluation helpers shared by scripts/train.py and the Colab notebook."""
import copy
import math
import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from .model import CharModel


def clip(gradients: Dict[str, np.ndarray], maxValue: float) -> Dict[str, np.ndarray]:
    """Clip every gradient entry to [-maxValue, maxValue] to stop exploding gradients (Dinosaurus Island lab)."""
    gradients = copy.deepcopy(gradients)
    for g in gradients.values():
        np.clip(g, -maxValue, maxValue, out=g)
    return gradients


class Adam:
    def __init__(self, parameters, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.b1, self.b2, self.eps, self.t = beta1, beta2, epsilon, 0
        self.v = {k: np.zeros_like(p) for k, p in parameters.items()}
        self.s = {k: np.zeros_like(p) for k, p in parameters.items()}

    def update(self, parameters, gradients, lr):
        self.t += 1
        for k, p in parameters.items():
            g = gradients["d" + k]
            self.v[k] = self.b1 * self.v[k] + (1 - self.b1) * g
            self.s[k] = self.b2 * self.s[k] + (1 - self.b2) * g * g
            v_hat = self.v[k] / (1 - self.b1 ** self.t)
            s_hat = self.s[k] / (1 - self.b2 ** self.t)
            p -= (lr * v_hat / (np.sqrt(s_hat) + self.eps)).astype(p.dtype)


def length_batches(names: Sequence[str], batch_size: int, rng: np.random.Generator) -> List[np.ndarray]:
    """Group names of similar length (less padding), then shuffle the order of the groups."""
    order = np.lexsort((rng.random(len(names)), [len(n) for n in names]))
    groups = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(groups)
    return groups


def mean_loss(model: CharModel, names: Sequence[str], regions: Sequence[str], batch_size: int = 512) -> float:
    """Average cross-entropy per letter (nats), over all letters and end tokens of all names."""
    total, count = 0.0, 0
    idx = np.argsort([len(n) for n in names])
    for i in range(0, len(idx), batch_size):
        sel = idx[i:i + batch_size]
        batch = model.make_batch([names[j] for j in sel], [regions[j] for j in sel])
        n = float(batch.mask.sum())
        loss, _ = model.loss_and_gradients(batch, gradients=False)
        total, count = total + loss * n, count + n
    return total / count


def train(model: CharModel, train_names, train_regions, val_names, val_regions, epochs: int = 10,
          batch_size: int = 64, lr: float = 3e-3, min_lr: float = 2e-4, clip_value: float = 5.0, seed: int = 0,
          log: Callable[[str], None] = print, max_minutes: Optional[float] = None,
          on_epoch: Optional[Callable[[int, CharModel], None]] = None, dropout: float = 0.0) -> List[dict]:
    """Mini-batch training with Adam and cosine learning-rate decay. Keeps the parameters from the
    epoch with the lowest validation loss. Returns the per-epoch history."""
    rng = np.random.default_rng(seed)
    opt = Adam(model.parameters)
    steps_per_epoch = math.ceil(len(train_names) / batch_size)
    total_steps, step = epochs * steps_per_epoch, 0
    history, start = [], time.time()
    best_val, best_params = float("inf"), copy.deepcopy(model.parameters)
    for epoch in range(1, epochs + 1):
        running, seen = 0.0, 0
        for sel in length_batches(train_names, batch_size, rng):
            batch = model.make_batch([train_names[j] for j in sel], [train_regions[j] for j in sel])
            loss, grads = model.loss_and_gradients(batch, dropout=dropout, rng=rng)
            grads = clip(grads, clip_value)
            rate = min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * step / total_steps))
            opt.update(model.parameters, grads, rate)
            running, seen, step = running + loss * len(sel), seen + len(sel), step + 1
        val = mean_loss(model, val_names, val_regions)
        history.append({"epoch": epoch, "train_loss": running / seen, "val_loss": val,
                        "minutes": round((time.time() - start) / 60, 2)})
        log(f"[{model.cell}] epoch {epoch:2d}/{epochs}  train {running / seen:.4f}  val {val:.4f}  "
            f"({history[-1]['minutes']:.1f} min)")
        if on_epoch:
            on_epoch(epoch, model)
        if val < best_val:
            best_val, best_params = val, copy.deepcopy(model.parameters)
        if max_minutes and (time.time() - start) / 60 > max_minutes:
            log("time budget reached, stopping early")
            break
    model.parameters = best_params
    return history


def region_log_likelihoods(model: CharModel, names: Sequence[str]) -> np.ndarray:
    """log p(name | region) for every name and region, shape (len(names), n_regions)."""
    R = np.eye(model.n_regions, dtype=model.dtype)
    return np.array([model.letter_log_probs(n, R).sum(axis=0) for n in names])


def fit_temperature(ll: np.ndarray, true_idx: np.ndarray) -> float:
    """Temperature tau for p(region | name) = softmax(log p(name | region) / tau), chosen to minimise
    the validation negative log-likelihood. tau > 1 means raw likelihood ratios are over-confident."""
    def nll(tau):
        z = ll / tau
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return -logp[np.arange(len(true_idx)), true_idx].mean()
    grid = np.exp(np.linspace(np.log(0.3), np.log(20), 200))
    return float(grid[np.argmin([nll(t) for t in grid])])
