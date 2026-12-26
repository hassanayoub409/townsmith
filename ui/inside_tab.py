"""Tab 4: what the network does, how it learned, and how good it is."""
import numpy as np
import streamlit as st

from townsmith.charset import pretty
from townsmith.forge import Forge
from townsmith.regions import BY_CODE, CODES

from .charts import confusion, learning_curves, next_letter_bars, region_bits, state_heatmap
from .components import kpis, step

VIEWS = ["Step through a name", "Watch it learn", "How well it works", "The maths"]
NAMES = {"rnn": "RNN", "lstm": "LSTM"}


def render(forge: Forge):
    view = st.segmented_control("View", VIEWS, default=VIEWS[0], label_visibility="collapsed", key="inside_view")
    {VIEWS[0]: _step_through, VIEWS[1]: _watch_learn, VIEWS[2]: _scorecard, VIEWS[3]: _maths}[view or VIEWS[0]](forge)


def _step_through(forge: Forge):
    c1, c2 = st.columns([0.5, 0.5])
    raw = c1.text_input("Name", value="Aberystwyth", max_chars=24, key="trace_name")
    region = c2.selectbox("Read it as a name from", CODES, index=CODES.index("WLS"),
                          format_func=lambda c: BY_CODE[c].label, key="trace_region")
    name = forge.alphabet.fit(raw) if raw else None
    if not name:
        st.info("Type a name in Latin letters.")
        return
    trace = forge.model.trace(name, forge.model.region_vectors([region])[:, 0])
    letters = [""] + list(name)          # what has been read before each step
    t = st.slider("Letters read so far", 0, len(name), min(4, len(name)), key=f"trace_t_{name}")
    read = pretty(name[:t]) if t else "(nothing yet)"
    actual = (name + "\n")[t]

    left, right = st.columns([0.38, 0.62], gap="large")
    with left:
        st.markdown(step(1, f"After reading “{read}”, what comes next?"), unsafe_allow_html=True)
        p = trace["probs"][t]
        top = [(forge.alphabet.chars[i], float(p[i])) for i in np.argsort(-p)[:8]]
        if actual not in [c for c, _ in top]:
            top.append((actual, float(p[forge.alphabet.index[actual]])))
        st.altair_chart(next_letter_bars(top, actual), width="stretch", theme=None)
        nxt = "the end of the name" if actual == "\n" else f"“{actual}”"
        st.caption(f"Amber: what actually comes next, {nxt}. The model only sees the letters so far "
                   f"and the region; it outputs one probability for each of its {len(forge.alphabet)} symbols.")
    with right:
        st.markdown(step(2, "Its memory: the hidden state a⟨t⟩"), unsafe_allow_html=True)
        hidden = trace["hidden"]                  # (steps, units)
        order = np.argsort(np.abs(hidden).mean(axis=0))[::-1][:48]
        st.altair_chart(state_heatmap(hidden[:, order], letters, "48 most active hidden units (rows), one column "
                                      "per step", t), width="stretch", theme=None)
        if forge.cell == "lstm":
            mem = np.array([g["memory"] for g in trace["gates"]])
            mem = np.tanh(mem[:, order])
            st.altair_chart(state_heatmap(mem, letters, "LSTM memory cell c⟨t⟩ (squashed with tanh) for the same units", t),
                            width="stretch", theme=None)
            forget = np.array([g["forget"].mean() for g in trace["gates"]])
            st.caption(f"Average forget gate at this step: {forget[t]:.2f} (1 = keep everything in memory, 0 = wipe it).")
        st.caption("Each column is the vector the network carries from one letter to the next: everything it "
                   "remembers about the name so far. Green is positive, amber negative. The current step is shown at full strength, "
                   "the rest are faded.")


def _watch_learn(forge: Forge):
    snaps = forge.report["samples_by_epoch"]
    region = st.selectbox("Region", CODES, index=CODES.index("FIN"), format_func=lambda c: BY_CODE[c].label,
                          key="learn_region")
    st.markdown(step(1, "Names the model invented at different points in training"), unsafe_allow_html=True)
    cols = []
    total, best = len(forge.report["history"]), forge.report["best_epoch"]
    for key in sorted((k for k in snaps if k != "final"), key=int) + ["final"]:
        title = f"after epoch {key}" if key != "final" else f"final model (epoch {best} of {total})"
        names = "<br>".join(pretty(n) for n in snaps[key].get(region, [])) or "–"
        cols.append(f'<div><div class="lbl">{title}</div><p>{names}</p></div>')
    st.markdown(f'<div class="ts-epochs">{"".join(cols)}</div>', unsafe_allow_html=True)
    trained = sum(v["train"] for v in forge.results["data"]["counts"].values())
    st.caption(f"One epoch is one pass over all {trained:,} training names. The final model is the epoch with the "
               "lowest validation loss.")
    st.markdown(step(2, "Learning curves"), unsafe_allow_html=True)
    st.altair_chart(learning_curves(forge.results), width="stretch", theme=None)
    st.caption("Bits per letter is the average surprise of the model at the next letter of a real name it was "
               "not trained on. Fewer bits means better predictions. The dotted grey line is a count-based "
               "n-gram model on the test split, the classic way to do this without a neural network.")


def _scorecard(forge: Forge):
    res, rep = forge.results, forge.report
    ng = res["baselines"]["ngram"]
    best = res["best"]
    novelty = np.mean(list(rep["novelty"].values()))
    st.markdown(step(1, f"Measured on {sum(v['test'] for v in res['data']['counts'].values()):,} real names "
                        "the models never saw"), unsafe_allow_html=True)
    st.markdown(kpis([(f"{NAMES[forge.cell]}: bits per letter (uniform guessing: {res['uniform_bits']:.1f})",
                       f"{rep['test_bits']:.2f}"),
                      (f"{NAMES[forge.cell]}: names placed in the right region", f"{rep['accuracy']:.1%}"),
                      (f"{NAMES[forge.cell]}: right region in its top 3", f"{rep['top3']:.1%}"),
                      (f"{NAMES[forge.cell]}: invented names that are new", f"{novelty:.1%}")]),
                unsafe_allow_html=True)

    mean = lambda d: float(np.mean(list(d.values())))
    rows = [{"model": f"{NAMES[c]} ({r['units']} units)" + (" · default" if c == best else ""),
             "bits per letter (lower is better)": round(r["test_bits"], 3), "right region": f"{r['accuracy']:.1%}",
             "right region in top 3": f"{r['top3']:.1%}", "samples copying a training name (lower is better)": f"{mean(r['memorised']):.1%}",
             "numbers stored": f"{r['n_params']:,}"} for c, r in res["models"].items()]
    rows.append({"model": f"{ng['n']}-gram counts", "bits per letter (lower is better)": round(ng["test_bits"], 3),
                 "right region": f"{ng['accuracy']:.1%}", "right region in top 3": f"{ng['top3']:.1%}",
                 "samples copying a training name (lower is better)": f"{mean(ng['memorised']):.1%}" if "memorised" in ng else "–",
                 "numbers stored": f"{ng['entries']:,}" if "entries" in ng else "–"})
    st.dataframe(rows, hide_index=True, width="stretch")

    winner = min(res["models"], key=lambda c: res["models"][c]["test_bits"])
    w = res["models"][winner]
    gap = ng["test_bits"] - w["test_bits"]
    if abs(gap) < 0.02:
        verdict = (f"**At predicting the next letter, the {NAMES[winner]} and the {ng['n']}-gram are tied** "
                   f"({w['test_bits']:.3f} vs {ng['test_bits']:.3f} bits). Place names are short, so a model that "
                   f"looks back {ng['n'] - 1} letters already sees most of the name.")
    elif gap > 0:
        verdict = f"**The {NAMES[winner]} beats the {ng['n']}-gram by {gap:.2f} bits per letter.**"
    else:
        verdict = f"**The {ng['n']}-gram is ahead by {-gap:.2f} bits per letter.**"
    extras = []
    if "memorised" in ng and mean(ng["memorised"]) > mean(w["memorised"]):
        extras.append(f"the {ng['n']}-gram copies a training name {mean(ng['memorised']) / mean(w['memorised']):.1f}× "
                      f"as often when it invents (bad for a name generator)")
    if "entries" in ng:
        extras.append(f"it stores {ng['entries'] / w['n_params']:.1f}× as many numbers")
    if winner == "lstm" and "rnn" in res["models"]:
        extras.append(f"the plain RNN with a similar parameter budget scores {res['models']['rnn']['test_bits']:.2f} "
                      "bits, so the LSTM's gates earn their keep")
    st.markdown(verdict + (" But " + "; ".join(extras) + "." if extras else ""))

    left, right = st.columns([0.55, 0.45], gap="large")
    with left:
        st.markdown(step(2, f"Which regions get mixed up ({NAMES[forge.cell]})"), unsafe_allow_html=True)
        st.altair_chart(confusion(rep["confusion"], res["data"]["regions"]), width="stretch", theme=None)
        conf = np.array(rep["confusion"], float)
        share = conf / conf.sum(axis=1, keepdims=True)
        np.fill_diagonal(share, 0)
        pairs = np.dstack(np.unravel_index(np.argsort(-share.ravel())[:3], share.shape))[0]
        codes = res["data"]["regions"]
        st.caption("Each row is 100% of one region's test names. Most-confused: " + "; ".join(
            f"{share[i, j]:.0%} of {BY_CODE[codes[i]].name} names sound {BY_CODE[codes[j]].name}" for i, j in pairs) + ".")
    with right:
        st.markdown(step(3, "How predictable each region is"), unsafe_allow_html=True)
        st.altair_chart(region_bits(res), width="stretch", theme=None)
        rb = rep["region_bits"]
        ranked = sorted(rb, key=rb.get)
        st.caption(f"Most predictable: {', '.join(BY_CODE[c].name for c in ranked[:2])} "
                   f"({rb[ranked[0]]:.2f} bits per letter). Least: "
                   f"{', '.join(BY_CODE[c].name for c in ranked[-2:])} ({rb[ranked[-1]]:.2f}). "
                   "Fewer bits means the region's names follow more regular patterns.")


def _maths(forge: Forge):
    st.markdown(step(1, "One step of the network"), unsafe_allow_html=True)
    st.markdown("At step *t* the input **x⟨t⟩** is the previous letter as a one-hot vector (all zeros at the "
                "start), stacked on a one-hot vector for the region. The network updates its hidden state and "
                "outputs a probability for every possible next letter:")
    if forge.cell == "rnn":
        st.latex(r"a^{\langle t \rangle} = \tanh\left(W_{aa}\, a^{\langle t-1 \rangle} + W_{ax}\, x^{\langle t \rangle} + b_a\right)"
                 r"\qquad \hat{y}^{\langle t \rangle} = \mathrm{softmax}\left(W_{ya}\, a^{\langle t \rangle} + b_y\right)")
    else:
        st.latex(r"\Gamma_f = \sigma(W_f[a^{\langle t-1\rangle}, x^{\langle t\rangle}] + b_f),\;"
                 r"\Gamma_u = \sigma(W_i[\cdot] + b_i),\;\Gamma_o = \sigma(W_o[\cdot] + b_o),\;"
                 r"\tilde{c}^{\langle t\rangle} = \tanh(W_c[\cdot] + b_c)")
        st.latex(r"c^{\langle t\rangle} = \Gamma_f \odot c^{\langle t-1\rangle} + \Gamma_u \odot \tilde{c}^{\langle t\rangle}"
                 r"\qquad a^{\langle t\rangle} = \Gamma_o \odot \tanh(c^{\langle t\rangle})"
                 r"\qquad \hat{y}^{\langle t\rangle} = \mathrm{softmax}(W_y a^{\langle t\rangle} + b_y)")
    st.markdown(step(2, "Training"), unsafe_allow_html=True)
    st.markdown(
        "- **Loss:** cross-entropy of the true next letter, averaged over every letter (and end-of-name) in a batch "
        "of 64 names. Shorter names are padded and the padding is masked out.\n"
        "- **Backpropagation through time** by hand: the gradient flows back from each output to the hidden state, "
        "and from each hidden state to the one before it. Every gradient is checked numerically in the tests.\n"
        "- **Gradient clipping** to ±5 per entry against exploding gradients, then an **Adam** update with a "
        "cosine-decaying learning rate.\n"
        "- **Dropout** on the connection from the hidden state to the output: during training a random "
        f"{forge.report.get('dropout', 0):.0%} of the hidden units are hidden from the output layer at each step, "
        "so the network can't lean on any single unit. The parameters from the epoch with the best validation "
        "loss are kept.")
    st.markdown(step(3, "Using it"), unsafe_allow_html=True)
    st.markdown(
        "- **Inventing:** sample a letter from ŷ, feed it back in as the next input, and stop at the end token. "
        "*Style* divides the log-probabilities by a temperature before sampling.\n"
        "- **Blending two regions:** run the network twice with the two region vectors and sample from "
        r"$p \propto p_A^{1-w}\, p_B^{w}$, so each letter has to be plausible in both.""\n"
        "- **Sound check:** a name's probability under each region is the product of its letter probabilities. "
        "Bayes' rule with equal priors turns those into p(region | name), softened by a temperature fitted on "
        "validation names so the percentages are calibrated.")
