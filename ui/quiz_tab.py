"""Tab 3: can you tell a real town from one the RNN made up?"""
from html import escape

import numpy as np
import pandas as pd
import streamlit as st

from townsmith.forge import Forge
from townsmith.regions import BY_CODE, CODES

from .components import step

ROUNDS = 10
ANY = "ANY"


def _new_game(forge: Forge, mode: str):
    st.session_state.quiz = {"mode": mode, "round": 0, "score": 0, "fooled": 0, "answer": None,
                             "rng": np.random.default_rng(), "log": []}
    _next(forge)


def _next(forge: Forge):
    q = st.session_state.quiz
    region = q["mode"] if q["mode"] != ANY else CODES[int(q["rng"].integers(len(CODES)))]
    q["item"], q["answer"] = forge.quiz_item(region, q["rng"]), None
    q["round"] += 1


def _answer(said_real: bool):
    q = st.session_state.quiz
    item = q["item"]
    right = said_real == item["real"]
    q["answer"] = said_real
    q["score"] += right
    q["fooled"] += (not right) and (not item["real"])
    q["log"].append({"name": item["display"], "region": BY_CODE[item["region"]].name,
                     "truth": "real" if item["real"] else "invented", "you said": "real" if said_real else "invented",
                     "result": "right" if right else "wrong"})


def render(forge: Forge):
    ss = st.session_state
    c1, c2, c3 = st.columns([0.4, 0.3, 0.3], vertical_alignment="bottom")
    mode = c1.selectbox("Names from", [ANY] + CODES, format_func=lambda c: "Any region" if c == ANY else BY_CODE[c].label)
    if c2.button("New game", width="stretch", icon=":material/restart_alt:") or "quiz" not in ss or ss.quiz["mode"] != mode:
        _new_game(forge, mode)
    q = ss.quiz
    c3.markdown(f"**Round {min(q['round'], ROUNDS)} of {ROUNDS}** · score **{q['score']}**")

    item = q["item"]
    st.markdown(step(1, f"Is this a real place in {BY_CODE[item['region']].label}, or did the RNN invent it?"),
                unsafe_allow_html=True)
    st.markdown(f'<div class="ts-quizname">{escape(item["display"])}</div>', unsafe_allow_html=True)

    if q["answer"] is None:
        b1, b2 = st.columns(2)
        b1.button("It's a real place", width="stretch", type="primary", icon=":material/location_on:",
                  on_click=_answer, args=(True,))
        b2.button("The RNN made it up", width="stretch", icon=":material/smart_toy:", on_click=_answer, args=(False,))
        st.caption("Real names come from the test split: the model never saw them during training. "
                   "Both kinds are written with the same capitalisation rules, so spelling style gives nothing away.")
        return

    right = q["answer"] == item["real"]
    verdict = "Correct!" if right else "Not quite."
    if item["real"]:
        p = item["place"]
        detail = (f"<b>{escape(p.display)}</b> is a real place in {BY_CODE[p.region].name}. "
                  f'<a href="{p.map_url}" target="_blank">See it on OpenStreetMap</a>')
    else:
        detail = (f"The RNN invented it. It is more typical than <b>{item['typicality']:.0f}%</b> of real "
                  f"{BY_CODE[item['region']].adjective} names the model never saw, and no place in the dataset has this name.")
    st.markdown(f'<div class="ts-result {"ok" if right else "no"}"><b>{verdict}</b> {detail}</div>',
                unsafe_allow_html=True)
    if item["real"]:
        st.map(pd.DataFrame({"lat": [p.lat], "lon": [p.lon]}), zoom=6, height=260, color="#D9361E", size=1500)

    if q["round"] < ROUNDS:
        st.button("Next name", type="primary", icon=":material/arrow_forward:", on_click=_next, args=(forge,))
    else:
        st.markdown(step(2, "Final score"), unsafe_allow_html=True)
        invented = sum(1 for r in q["log"] if r["truth"] == "invented")
        msg = (f"You got **{q['score']} of {ROUNDS}** right. The RNN fooled you with "
               f"**{q['fooled']} of its {invented}** invented names.")
        st.markdown(msg)
        st.dataframe(pd.DataFrame(q["log"]), hide_index=True, width="stretch")
        st.button("Play again", type="primary", icon=":material/restart_alt:", on_click=_new_game, args=(forge, mode))
