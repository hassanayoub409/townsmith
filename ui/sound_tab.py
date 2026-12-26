"""Tab 2: check how any name sounds, and why."""
from html import escape

import streamlit as st

from townsmith.charset import pretty
from townsmith.forge import Forge
from townsmith.regions import BY_CODE, CODES

from .charts import region_probabilities
from .components import letter_tiles, step

EXAMPLES = ["Winterfell", "Hogsmeade", "Llareggub", "Macondo", "Rivendell", "Kuusamo", "Szentendre", "Ballykissangel"]


def _say(c: str) -> str:
    return "the end of the name" if c == "\n" else ("a space" if c == " " else f"“{c}”")


def _pick_example():
    st.session_state.sound_name = st.session_state.sound_example


def render(forge: Forge):
    ss = st.session_state
    ss.setdefault("sound_name", "Winterfell")
    st.markdown(step(1, "Type a name: real, invented, or from your manuscript"), unsafe_allow_html=True)
    c1, _ = st.columns([0.5, 0.5])
    raw = c1.text_input("Name", key="sound_name", label_visibility="collapsed", max_chars=40,
                        placeholder="e.g. Winterfell")
    st.pills("Or try a famous one", EXAMPLES, key="sound_example", on_change=_pick_example)
    name = forge.alphabet.fit(raw) if raw else None
    if not name:
        st.info("Type a name in Latin letters to hear how it sounds to the model.")
        return
    if len(name) > 30:
        name = name[:30]

    probs = forge.sounds_like(name)
    ranked = sorted(probs, key=probs.get, reverse=True)
    top = ranked[0]
    left, right = st.columns([0.42, 0.58], gap="large")
    with left:
        st.markdown(step(2, "Where it sounds from"), unsafe_allow_html=True)
        conf = probs[top]
        hedge = "almost certainly" if conf > .9 else ("most likely" if conf > .5 else "a toss-up, leaning")
        runner = f"then {BY_CODE[ranked[1]].label} ({probs[ranked[1]]:.0%})"
        st.markdown(f'<div class="ts-verdict">{escape(pretty(name))} sounds {hedge} like {BY_CODE[top].label}'
                    f'<small>{conf:.0%} · {escape(runner)}</small></div>', unsafe_allow_html=True)
        real = forge.real.get(name, [])
        if real:
            spots = ", ".join(f"[{escape(p.display)}, {BY_CODE[p.region].name}]({p.map_url})" for p in real[:3])
            st.success(f"This is a real place: {spots}" + (f" and {len(real) - 3} more" if len(real) > 3 else ""),
                       icon=":material/location_on:")
        st.altair_chart(region_probabilities(probs, top), width="stretch", theme=None)
        st.caption("Probabilities assume every region is equally likely before you see the name, and were "
                   "calibrated on held-out real names so that “80%” is right about 80% of the time.")

    with right:
        st.markdown(step(3, "Letter by letter"), unsafe_allow_html=True)
        target = st.segmented_control("Judge it as a name from", ranked[:3] + ["other"], default=top,
                                      format_func=lambda c: "Other…" if c == "other" else BY_CODE[c].label,
                                      key=f"sound_target_{name}") or top
        if target == "other":
            target = st.selectbox("Region", CODES, format_func=lambda c: BY_CODE[c].label, key=f"sound_other_{name}")
        rows = forge.letter_report(name, target)
        st.markdown(letter_tiles(rows), unsafe_allow_html=True)
        typ = forge.typicality(name, target)
        adj = BY_CODE[target].adjective
        article = "an" if adj[0] in "AEIOU" else "a"
        st.markdown(f"Judged as {article} {adj} name, it is **more typical than {typ:.0f}%** "
                    f"of real {adj} places the model never saw.")

        worst = sorted(rows, key=lambda r: -r["bits"])[:2]
        tips = []
        for r in worst:
            if r["bits"] < 4:
                continue
            prefix = pretty(name[:r["pos"]]) if r["pos"] else "the start"
            alts = [c for c, _ in r["expected"] if c != r["char"]][:3]
            tips.append(f"- After **{escape(prefix)}**, {_say(r['char'])} is a surprise ({r['prob']:.1%}). "
                        f"{adj} names usually continue with "
                        + ", ".join(_say(c) for c in alts) + ".")
        if tips:
            st.markdown(f"**To make it sound more {adj}:**\n" + "\n".join(tips))
        else:
            st.markdown(f"No letter stands out: every step is something {adj} names often do.")
