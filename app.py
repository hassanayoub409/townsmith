"""Townsmith: believable place names from a character-level RNN written from scratch in NumPy.

Run with:  streamlit run app.py
"""
import json

import streamlit as st

from townsmith.forge import Forge
from townsmith.paths import MODELS_DIR, PLACES_FILE, RESULTS_FILE, weights_file
from townsmith.regions import REGIONS
from ui import about_tab, forge_tab, inside_tab, quiz_tab, sound_tab
from ui.theme import CSS

st.set_page_config(page_title="Townsmith · place names from an RNN", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

NAMES = {"rnn": "RNN", "lstm": "LSTM"}


@st.cache_resource(show_spinner="Loading the model and 158,000 place names…")
def load(cell: str) -> Forge:
    return Forge(cell)


if not RESULTS_FILE.exists() or not PLACES_FILE.exists():
    st.title("Townsmith")
    st.error(f"Model files are missing. Expected `{RESULTS_FILE.name}` and the weights in `{MODELS_DIR}`, and "
             f"`{PLACES_FILE.name}` in `data/`.")
    st.markdown("Build them with `python scripts/prepare_data.py` and then `python scripts/train.py` (about an "
                "hour on a laptop), or use the Colab notebook in `notebooks/`. See the README.")
    st.stop()

results = json.loads(RESULTS_FILE.read_text())
cells = [c for c in results["models"] if weights_file(c).exists()]
default = results.get("best", cells[0])

with st.sidebar:
    st.markdown("### Engine")
    cell = st.radio("Network", cells, index=cells.index(default), label_visibility="collapsed",
                    format_func=lambda c: f"{NAMES[c]} · {results['models'][c]['n_params']:,} parameters"
                                          + (" (best on validation)" if c == default else ""))
    rep = results["models"][cell]
    st.caption(f"{rep['units']} hidden units, trained for {len(rep['history'])} epochs. "
               f"Test score {rep['test_bits']:.2f} bits per letter, region accuracy {rep['accuracy']:.0%}.")
    st.markdown("### Regions")
    st.caption(", ".join(r.name for r in REGIONS) + ".")
    st.markdown("---")
    st.caption("Place names © GeoNames, CC BY 4.0. Method from the DeepLearning.AI Sequence Models course. "
               "See the About tab.")

forge = load(cell)
total = sum(sum(v.values()) for v in results["data"]["counts"].values())
st.markdown(f"""
<div class="ts-hero">
  <div>
    <h1>Townsmith</h1>
    <div class="tag">Believable place names for worlds that don't exist yet. A recurrent neural network, written
    from scratch in NumPy, learned how real towns and villages sound in {len(REGIONS)} regions. Use it to name
    the places in your novel, game or map.</div>
  </div>
  <div class="stats">
    <div class="ts-stat"><b>{total / 1000:.0f}k</b><span>real place names</span></div>
    <div class="ts-stat"><b>{len(REGIONS)}</b><span>regions</span></div>
    <div class="ts-stat"><b>{rep['accuracy']:.0%}</b><span>region accuracy</span></div>
  </div>
</div>
""", unsafe_allow_html=True)

tabs = st.tabs(["Forge names", "Sound check", "Real or invented?", "Inside the RNN", "About"])
for tab, module in zip(tabs, [forge_tab, sound_tab, quiz_tab, inside_tab, about_tab]):
    with tab:
        module.render(forge)
