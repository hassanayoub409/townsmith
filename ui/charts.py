"""Altair charts. One axis per chart, recessive grid, neutral text; brand colours only on marks."""
import altair as alt
import numpy as np
import pandas as pd

from townsmith.regions import BY_CODE

from .theme import AMBER, GREEN, GREY, INK, LINE, MUTED, RED

FONT = "Source Sans Pro, sans-serif"


def _style(chart: alt.Chart) -> alt.Chart:
    return (chart.configure(font=FONT, background="transparent")
            .configure_view(stroke=None)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=LINE, domainColor=LINE, tickColor=LINE,
                            labelFontSize=12, titleFontSize=12, titleFontWeight="normal")
            .configure_legend(labelColor=INK, titleColor=MUTED, labelFontSize=12))


def region_probabilities(probs: dict, highlight: str) -> alt.Chart:
    df = pd.DataFrame([{"region": BY_CODE[c].label, "code": c, "p": p} for c, p in probs.items()])
    df["pct"] = (df.p * 100).round(1)
    df["show"] = np.where(df.p >= 0.01, df.pct.map(lambda v: f"{v:.0f}%"), "")
    order = df.sort_values("p", ascending=False).region.tolist()
    base = alt.Chart(df).encode(
        y=alt.Y("region:N", sort=order, title=None, axis=alt.Axis(labelLimit=200, ticks=False, domain=False)),
        x=alt.X("p:Q", title=None, axis=alt.Axis(format="%", grid=True, tickCount=4), scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("region:N", title="Region"), alt.Tooltip("pct:Q", title="Probability (%)")])
    bars = base.mark_bar(cornerRadiusEnd=4, height=14).encode(
        color=alt.condition(alt.datum.code == highlight, alt.value(GREEN), alt.value(GREY)))
    text = base.mark_text(align="left", dx=5, color=INK, fontSize=12).encode(text="show:N")
    return _style((bars + text).properties(height=len(df) * 24))


def next_letter_bars(expected, actual: str) -> alt.Chart:
    label = lambda c: "end" if c == "\n" else ("space" if c == " " else c)
    df = pd.DataFrame([{"letter": label(c), "p": p, "actual": c == actual} for c, p in expected])
    df["pct"] = (df.p * 100).round(1)
    base = alt.Chart(df).encode(
        y=alt.Y("letter:N", sort="-x", title=None,
                axis=alt.Axis(labelFontSize=15, labelColor=INK, ticks=False, domain=False, labelOverlap=False)),
        x=alt.X("p:Q", title="Probability of being next", axis=alt.Axis(format="%", tickCount=4)),
        tooltip=[alt.Tooltip("letter:N"), alt.Tooltip("pct:Q", title="Probability (%)")])
    bars = base.mark_bar(cornerRadiusEnd=4, height=16).encode(
        color=alt.condition(alt.datum.actual, alt.value(AMBER), alt.value(GREY)))
    text = base.mark_text(align="left", dx=5, color=INK).encode(text=alt.Text("pct:Q", format=".0f"))
    return _style((bars + text).properties(height=len(df) * 32))


def state_heatmap(values: np.ndarray, letters, title: str, current: int) -> alt.Chart:
    """values: (steps, units) in [-1, 1]. Diverging: amber for negative, white for 0, green for positive."""
    steps, units = values.shape
    df = pd.DataFrame({"step": np.repeat(np.arange(steps), units), "unit": np.tile(np.arange(units), steps),
                       "v": values.ravel().round(3)})
    df["after"] = df.step.map(lambda s: letters[s] or "start")
    df["now"] = df.step == current
    heat = alt.Chart(df).mark_rect().encode(
        x=alt.X("step:O", title="after reading…", axis=alt.Axis(labelExpr=_label_expr(letters), labelAngle=0,
                                                                labelFontSize=13, ticks=False, domain=False)),
        y=alt.Y("unit:O", axis=None),
        color=alt.Color("v:Q", title=None, scale=alt.Scale(domain=[-1, 0, 1], range=[AMBER, "#FFFFFF", GREEN]),
                        legend=alt.Legend(orient="right", gradientLength=120, values=[-1, 0, 1])),
        opacity=alt.condition(alt.datum.now, alt.value(1.0), alt.value(0.35)),   # the current step stands out
        tooltip=[alt.Tooltip("after:N", title="After"), alt.Tooltip("unit:O", title="Unit"),
                 alt.Tooltip("v:Q", title="Activation")])
    return _style(heat.properties(height=240, title=alt.TitleParams(title, anchor="start", color=INK,
                                                                    fontSize=13, fontWeight="normal")))


def _label_expr(letters) -> str:
    show = lambda c: {"": "start", " ": "␣", "'": "\\'"}.get(c, c)
    cases = " : ".join(f"datum.value == {i} ? '{show(c)}'" for i, c in enumerate(letters))
    return f"{cases} : ''"


def learning_curves(results: dict) -> alt.Chart:
    rows = []
    styles = {"rnn": ("RNN", GREEN, []), "lstm": ("LSTM", RED, [6, 4])}
    for cell, rep in results["models"].items():
        for h in rep["history"]:
            rows.append({"model": styles[cell][0], "epoch": h["epoch"], "bits": round(h["val_bits"], 4)})
    df = pd.DataFrame(rows)
    names = [styles[c][0] for c in results["models"]]
    colours = [styles[c][1] for c in results["models"]]
    dashes = [styles[c][2] for c in results["models"]]
    lo, hi = df.bits.min(), max(df.bits.max(), results["baselines"]["ngram"]["test_bits"])
    y = alt.Y("bits:Q", title="validation bits per letter (lower is better)",
              scale=alt.Scale(domain=[np.floor(lo * 10) / 10 - 0.05, np.ceil(hi * 10) / 10 + 0.05]))
    lines = alt.Chart(df).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=40, filled=True)).encode(
        x=alt.X("epoch:Q", title="epoch", axis=alt.Axis(tickMinStep=1, format="d"),
                scale=alt.Scale(domain=[1, int(df.epoch.max())], nice=False)), y=y,
        color=alt.Color("model:N", scale=alt.Scale(domain=names, range=colours), legend=alt.Legend(orient="top", title=None)),
        strokeDash=alt.StrokeDash("model:N", scale=alt.Scale(domain=names, range=dashes), legend=None),
        tooltip=["model:N", "epoch:Q", alt.Tooltip("bits:Q", format=".3f")])
    last = df.sort_values("epoch").groupby("model").tail(1)
    labels = alt.Chart(last).mark_text(align="left", dx=8, fontSize=12, color=INK).encode(
        x="epoch:Q", y="bits:Q", text="model:N")
    ng = results["baselines"]["ngram"]
    rule_df = pd.DataFrame({"bits": [ng["test_bits"]], "label": [f"{ng['n']}-gram counts baseline"]})
    rule = alt.Chart(rule_df).mark_rule(color=MUTED, strokeDash=[2, 3]).encode(y="bits:Q")
    rule_text = alt.Chart(rule_df).mark_text(align="left", dy=-7, x=4, color=MUTED, fontSize=12).encode(
        y="bits:Q", text="label:N")
    return _style((lines + labels + rule + rule_text).properties(height=300))


def confusion(conf, codes) -> alt.Chart:
    conf = np.array(conf, float)
    share = conf / conf.sum(axis=1, keepdims=True)
    labels = [BY_CODE[c].name for c in codes]
    df = pd.DataFrame([{"true": labels[i], "pred": labels[j], "share": round(share[i, j], 3), "n": int(conf[i, j])}
                       for i in range(len(codes)) for j in range(len(codes))])
    df["txt"] = np.where(df.share >= 0.05, (df.share * 100).round().astype(int).astype(str), "")
    base = alt.Chart(df).encode(
        x=alt.X("pred:N", sort=labels, title="the model says it sounds like",
                axis=alt.Axis(labelAngle=-45, orient="top", labelOverlap=False, labelColor=INK, ticks=False, domain=False)),
        y=alt.Y("true:N", sort=labels, title="the place is really in",
                axis=alt.Axis(labelOverlap=False, labelColor=INK, ticks=False, domain=False)))
    rect = base.mark_rect(stroke="#FFFFFF", strokeWidth=2).encode(
        color=alt.condition("datum.share < 0.005", alt.value("#F6F3EA"),
                            alt.Color("share:Q", scale=alt.Scale(domain=[0, 1], range=["#E4EDD9", GREEN],
                                                                 interpolate="rgb"), legend=None)),
        tooltip=[alt.Tooltip("true:N", title="Really in"), alt.Tooltip("pred:N", title="Sounds like"),
                 alt.Tooltip("share:Q", title="Share of names", format=".1%"), alt.Tooltip("n:Q", title="Names")])
    text = base.mark_text(fontSize=11).encode(
        text="txt:N", color=alt.condition(alt.datum.share > 0.5, alt.value("#FFFFFF"), alt.value(INK)))
    return _style((rect + text).properties(height=480))


def region_bits(results: dict) -> alt.Chart:
    """Dot plot: test bits per letter in each region, for each model."""
    rows = []
    names = {"rnn": "RNN", "lstm": "LSTM"}
    for cell, rep in results["models"].items():
        rows += [{"model": names[cell], "region": BY_CODE[c].name, "bits": round(b, 3)} for c, b in rep["region_bits"].items()]
    ng = results["baselines"]["ngram"]
    rows += [{"model": f"{ng['n']}-gram", "region": BY_CODE[c].name, "bits": round(b, 3)} for c, b in ng["region_bits"].items()]
    df = pd.DataFrame(rows)
    order = df[df.model == names[results["best"]]].sort_values("bits").region.tolist()
    dom = [names[c] for c in results["models"]] + [f"{ng['n']}-gram"]
    rng = [GREEN if c == "rnn" else RED for c in results["models"]] + [MUTED]
    shapes = ["circle" if c == "rnn" else "diamond" for c in results["models"]] + ["square"]
    chart = alt.Chart(df).mark_point(size=90, filled=True, opacity=1).encode(
        y=alt.Y("region:N", sort=order, title=None, axis=alt.Axis(ticks=False, domain=False)),
        x=alt.X("bits:Q", title="test bits per letter (lower is better)", scale=alt.Scale(zero=False)),
        color=alt.Color("model:N", scale=alt.Scale(domain=dom, range=rng), legend=alt.Legend(orient="top", title=None)),
        shape=alt.Shape("model:N", scale=alt.Scale(domain=dom, range=shapes), legend=None),
        tooltip=["model:N", "region:N", alt.Tooltip("bits:Q", format=".3f")])
    return _style(chart.properties(height=len(order) * 26))
