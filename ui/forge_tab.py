"""Tab 1: invent names to order."""
import io

import pandas as pd
import streamlit as st

from townsmith.forge import Forge
from townsmith.regions import BY_CODE, CODES

from .components import name_card, step

STYLES = {"Classic": 0.6, "Balanced": 0.85, "Adventurous": 1.05, "Wild": 1.3}
STYLE_HELP = ("How far the model strays from the most common letter patterns. Classic sticks to the safest "
              "choices (it can repeat itself); Wild takes risks (more original, sometimes odd).")
COUNT = 12


def _label(code):
    return BY_CODE[code].label


def render(forge: Forge):
    ss = st.session_state
    ss.setdefault("forge_seed", 0)
    ss.setdefault("shortlist", {})

    left, right = st.columns([0.34, 0.66], gap="large")
    with left:
        st.markdown(step(1, "Describe the place"), unsafe_allow_html=True)
        with st.container(border=True):
            region = st.selectbox("It should sound like", CODES, index=CODES.index("WLS"), format_func=_label)
            st.caption(f"Listen for: {BY_CODE[region].hint}")
            other, blend = None, 0.0
            if st.toggle("Blend in a second region", help="Names that sound plausible in both places at once."):
                others = [c for c in CODES if c != region]
                other = st.selectbox("Second region", others, index=others.index("JPN") if "JPN" in others else 0,
                                     format_func=_label)
                blend = st.slider("How much of it", 10, 90, 40, step=10, format="%d%%") / 100
            prefix = st.text_input("Starts with (optional)", placeholder="e.g. Aber, Kil, Saint, Neu", max_chars=12)
            style = st.select_slider("Style", options=list(STYLES), value="Balanced", help=STYLE_HELP)
            lo, hi = st.slider("Length in letters", 3, 24, (5, 14))
            single = st.checkbox("One word only (no spaces or hyphens)")
            only_new = st.checkbox("Hide names of real places", value=True,
                                   help="Drop names that already exist anywhere in the dataset.")
            if st.button("Forge names", type="primary", width="stretch", icon=":material/auto_awesome:"):
                ss.forge_seed += 1
                ss.forge_request = None    # force a fresh draw

        if prefix and forge.alphabet.fit(prefix) is None:
            st.warning("The model can't read any letters of that prefix. Use Latin letters.")

    request = (forge.cell, region, other, blend, prefix.strip().lower(), style, lo, hi, single, only_new, ss.forge_seed)
    if ss.get("forge_request") != request:
        with st.spinner("Forging…"):
            ss.forged = forge.invent(region, COUNT, STYLES[style], prefix.strip(), other, blend, lo, hi,
                                     single, only_new, seed=hash(request) % (2 ** 31))
        ss.forge_request = request

    with right:
        title = f"{BY_CODE[region].name}" + (f" × {BY_CODE[other].name} ({blend:.0%})" if other else "")
        st.markdown(step(2, f"Pick the ones you like · {title}"), unsafe_allow_html=True)
        items = ss.forged
        if not items:
            st.info("No names fit all of those rules. Try a shorter prefix, a wider length range or a wilder style.")
        elif len(items) < COUNT:
            st.caption(f"Only {len(items)} names fit every rule; loosen one to see more.")
        for row in range(0, len(items), 3):
            cols = st.columns(3)
            for col, item in zip(cols, items[row:row + 3]):
                with col:
                    st.markdown(name_card(item), unsafe_allow_html=True)
                    saved = item.display in ss.shortlist
                    if st.button("Saved" if saved else "Save", key=f"save-{item.name}", width="stretch",
                                 icon=":material/bookmark_added:" if saved else ":material/bookmark_add:",
                                 type="tertiary"):
                        if saved:
                            ss.shortlist.pop(item.display)
                        else:
                            ss.shortlist[item.display] = {"name": item.display, "sounds_like": title,
                                                          **{f"typical_{r}": round(p) for r, p in item.typicality.items()}}
                        st.rerun()
        st.caption("The bar shows how typical a name is: the share of real place names (held out from training) "
                   "that the model finds *less* typical. Over 50% means it sounds more ordinary than an average real town.")

        st.markdown(step(3, f"Your shortlist ({len(ss.shortlist)})"), unsafe_allow_html=True)
        if not ss.shortlist:
            st.markdown('<span class="ts-muted">Save names to collect them here, then download the list.</span>',
                        unsafe_allow_html=True)
        else:
            st.markdown(" · ".join(f"**{n}**" for n in ss.shortlist))
            df = pd.DataFrame(ss.shortlist.values())
            c1, c2, c3 = st.columns(3)
            c1.download_button("Download .txt", "\n".join(ss.shortlist) + "\n", "townsmith-names.txt",
                               width="stretch", icon=":material/download:")
            buf = io.StringIO()
            df.to_csv(buf, index=False)
            c2.download_button("Download .csv", buf.getvalue(), "townsmith-names.csv", width="stretch",
                               icon=":material/table:")
            if c3.button("Clear shortlist", width="stretch"):
                ss.shortlist = {}
                st.rerun()
