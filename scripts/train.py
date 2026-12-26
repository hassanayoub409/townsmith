"""Train the RNN and the LSTM on data/places.csv.gz, evaluate both against an n-gram baseline,
and write models/rnn.npz, models/lstm.npz and models/results.json.

    python scripts/train.py                          # full run, a few hours on a laptop CPU
    python scripts/train.py --epochs 1 --limit 3000 --out /tmp/smoke    # 1-minute smoke test

Everything reported is measured on the held-out test split, which is never used for training or for
choosing anything. Choices (best epoch, n-gram order, calibration temperature) use the validation split.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from townsmith.charset import Alphabet                                   # noqa: E402
from townsmith.model import CharModel                                    # noqa: E402
from townsmith.ngram import NGram                                        # noqa: E402
from townsmith.paths import MODELS_DIR, PLACES_FILE, weights_file        # noqa: E402
from townsmith.regions import CODES                                      # noqa: E402
from townsmith.training import fit_temperature, region_log_likelihoods, train   # noqa: E402

LN2 = math.log(2)
SNAPSHOT_EPOCHS = {1, 2, 5}          # plus the final model: "watch it learn" in the app


def classify_report(ll: np.ndarray, true_idx: np.ndarray) -> dict:
    pred = ll.argmax(axis=1)
    top3 = (np.argsort(-ll, axis=1)[:, :3] == true_idx[:, None]).any(axis=1)
    R = ll.shape[1]
    conf = np.zeros((R, R), int)
    np.add.at(conf, (true_idx, pred), 1)
    return {"accuracy": float((pred == true_idx).mean()), "top3": float(top3.mean()), "confusion": conf.tolist()}


def bits_per_letter(lp_rows) -> float:
    total = sum(-r.sum() for r in lp_rows)
    return float(total / sum(len(r) for r in lp_rows) / LN2)


def ngram_novelty(lm: NGram, real: set, train_set: set, per_region_n: int = 400, seed: int = 123) -> dict:
    """Share of names sampled from the n-gram model that are new, and that copy a training name."""
    rng = np.random.default_rng(seed)
    novelty, memorised = {}, {}
    for code in CODES:
        s = [x for x in (lm.sample(code, rng) for _ in range(per_region_n)) if x]
        novelty[code] = float(np.mean([x not in real for x in s]))
        memorised[code] = float(np.mean([x in train_set for x in s]))
    return {"novelty": novelty, "memorised": memorised}


def per_region(df: pd.DataFrame, fn) -> dict:
    return {code: fn(g) for code, g in df.groupby("region")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=PLACES_FILE)
    ap.add_argument("--out", type=Path, default=MODELS_DIR)
    ap.add_argument("--cells", default="rnn,lstm")
    ap.add_argument("--rnn-units", type=int, default=512)
    ap.add_argument("--lstm-units", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None, help="default: 1e-3 for the RNN, 3e-3 for the LSTM")
    ap.add_argument("--dropout", type=float, default=None,
                    help="dropout on the hidden-to-output connection; default 0.2 for the RNN, 0.3 for the LSTM")
    ap.add_argument("--limit", type=int, default=0, help="use only this many names per region (smoke tests)")
    ap.add_argument("--max-minutes", type=float, default=None, help="time budget per model")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data, keep_default_na=False)
    if args.limit:
        share = df.split.map({"train": .9, "val": .05, "test": .05})
        df = df[df.groupby(["region", "split"]).cumcount() < (args.limit * share).clip(lower=10)]
    alphabet = Alphabet.from_names(df.name)
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    te_idx = np.array([CODES.index(r) for r in te.region])
    va_idx = np.array([CODES.index(r) for r in va.region])
    real = set(df.name)
    train_set = set(tr.name)
    print(f"{len(tr)} train / {len(va)} val / {len(te)} test names, {len(alphabet)} symbols")

    results = {
        "config": vars(args) | {"data": str(args.data.name), "out": str(args.out)},
        "data": {"alphabet": alphabet.chars[1:], "regions": CODES,
                 "counts": {c: {s: int(((df.region == c) & (df.split == s)).sum()) for s in ("train", "val", "test")}
                            for c in CODES}},
        "uniform_bits": math.log2(len(alphabet)),
        "models": {}, "baselines": {},
    }

    # ---------------------------------------------------------------- n-gram baseline
    t0 = time.time()
    best = None
    for n in (3, 4, 5, 6):
        for k in (0.03, 0.1, 0.3, 1.0):
            lm = NGram(n, k).fit(list(tr.name), list(tr.region))
            v = bits_per_letter([lm.letter_log_probs(a, r) for a, r in zip(va.name, va.region)])
            if best is None or v < best[0]:
                best = (v, n, k, lm)
    _, n, k, lm = best
    rows = [lm.letter_log_probs(a, r) for a, r in zip(te.name, te.region)]
    ll = np.array([[lm.letter_log_probs(a, c).sum() for c in CODES] for a in te.name])
    results["baselines"]["ngram"] = {
        "n": n, "k": k, "test_bits": bits_per_letter(rows),
        "region_bits": per_region(te.assign(lp=rows), lambda g: bits_per_letter(list(g.lp))),
        **classify_report(ll, te_idx), **ngram_novelty(lm, set(df.name), set(tr.name)),
        "entries": sum(len(c) for table in lm.counts.values() for c in table.values())}
    print(f"n-gram baseline: n={n}, k={k}, test {results['baselines']['ngram']['test_bits']:.3f} bits/letter, "
          f"region accuracy {results['baselines']['ngram']['accuracy']:.1%} ({time.time() - t0:.0f}s)")

    # ---------------------------------------------------------------- neural models
    for cell in args.cells.split(","):
        units = args.rnn_units if cell == "rnn" else args.lstm_units
        # a plain tanh RNN saturates at the LSTM's learning rate, so it gets a gentler one
        lr = args.lr or {"rnn": 1e-3, "lstm": 3e-3}[cell]
        # both networks overfit 140k names without it (validation loss turns up after ~12 epochs)
        dropout = args.dropout if args.dropout is not None else {"rnn": 0.2, "lstm": 0.3}[cell]
        model = CharModel(cell, alphabet, CODES, units, seed=args.seed)
        print(f"\n{cell.upper()}: {units} units, {model.n_params:,} parameters")
        snapshots = {}

        def snapshot(epoch, m, snapshots=snapshots):
            if epoch in SNAPSHOT_EPOCHS:
                rng = np.random.default_rng(epoch)
                snapshots[str(epoch)] = {c: [s for s in m.sample(m.region_vectors([c])[:, 0], 8, rng) if s][:6]
                                         for c in CODES}

        history = train(model, list(tr.name), list(tr.region), list(va.name), list(va.region),
                        epochs=args.epochs, batch_size=args.batch, lr=lr, seed=args.seed,
                        max_minutes=args.max_minutes, on_epoch=snapshot, dropout=dropout)
        for h in history:
            h["train_bits"], h["val_bits"] = h["train_loss"] / LN2, h["val_loss"] / LN2
        model.save(weights_file(cell, args.out))

        print("  evaluating...")
        rows = [model.letter_log_probs(a, model.region_vectors([r]))[:, 0] for a, r in zip(te.name, te.region)]
        ll_val = region_log_likelihoods(model, list(va.name))
        ll_test = region_log_likelihoods(model, list(te.name))
        tau = fit_temperature(ll_val, va_idx)

        # how typical is a name? mean bits per letter of real held-out names, as quantiles per region
        held = pd.concat([va, te])
        plaus = {}
        for code, g in held.groupby("region"):
            R = model.region_vectors([code])
            b = [-model.letter_log_probs(a, R)[:, 0].mean() / LN2 for a in g.name]
            plaus[code] = np.quantile(b, np.linspace(0, 1, 101)).round(4).tolist()

        rng = np.random.default_rng(123)
        novelty, memorised, final = {}, {}, {}
        for code in CODES:
            s = [x for x in model.sample(model.region_vectors([code])[:, 0], 400, rng) if x]
            novelty[code] = float(np.mean([x not in real for x in s]))
            memorised[code] = float(np.mean([x in train_set for x in s]))
            final[code] = s[:6]
        snapshots["final"] = final

        results["models"][cell] = {
            "units": units, "n_params": model.n_params, "lr": lr, "dropout": dropout, "history": history,
            "best_epoch": int(np.argmin([h["val_loss"] for h in history]) + 1),
            "test_bits": bits_per_letter(rows),
            "region_bits": per_region(te.assign(lp=rows), lambda g: bits_per_letter(list(g.lp))),
            "temperature": tau, **classify_report(ll_test, te_idx),
            "plausibility_quantiles": plaus, "novelty": novelty, "memorised": memorised,
            "samples_by_epoch": snapshots,
        }
        r = results["models"][cell]
        print(f"  test {r['test_bits']:.3f} bits/letter, region accuracy {r['accuracy']:.1%} "
              f"(top-3 {r['top3']:.1%}), temperature {tau:.2f}, novel {np.mean(list(novelty.values())):.1%}")

    if results["models"]:
        # the app's default engine: chosen on validation loss, so the test split stays untouched
        results["best"] = min(results["models"], key=lambda c: min(h["val_loss"] for h in results["models"][c]["history"]))
    (args.out / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False, default=float))
    print(f"\nwrote {args.out / 'results.json'}")


if __name__ == "__main__":
    main()
