"""Tab 5: what this is, where the data comes from, and its limits."""
import streamlit as st

from townsmith.forge import Forge
from townsmith.regions import REGIONS


def render(forge: Forge):
    counts = forge.results["data"]["counts"]
    trained = sum(v["train"] for v in counts.values())
    left, right = st.columns([0.6, 0.4], gap="large")
    with left:
        st.markdown(f"""
### The problem
Novelists, game designers, tabletop game masters and map makers need names for places that don't exist.
They have to sound right: a village in a story set in the Scottish Highlands should sound Scottish, and an
invented Nordic port shouldn't sound like a Tuscan hill town. Random name generators glue syllables together.
Townsmith learns from real place names instead.

### How it works
A **character-level recurrent neural network** read {trained:,} real town and village names from
{len(REGIONS)} regions, one letter at a time, and learned to predict the next letter. The same network,
told which region to imitate, can then
- **invent** names letter by letter,
- **score** any name to say how much it sounds like each region,
- **explain** which letters make a name sound out of place.

Everything, from the forward pass to backpropagation through time and the optimiser, is written from scratch
in NumPy. No deep learning framework is used.

### Limits
- It learns spelling, not pronunciation, and it doesn't know what the parts of a name mean. *Llan* means
  "church" in Welsh, but the model only knows that it is a common way to start.
- GeoNames mixes official names with farms, hamlets and districts, so some patterns (Hungarian *-puszta*,
  *-major*) are over-represented compared with what a reader would think of as a town.
- Names are in Latin letters only. Japanese names are romanised, and Turkish dotless ı is kept as its own letter.
- An invented name can still mean something rude or unfortunate in a language. Check before you print it on a map.
""")
    with right:
        st.markdown(f"""
### Data
Place names from **[GeoNames](https://www.geonames.org/)**, licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/): populated places (feature class P), cleaned and
capped at 12,000 names per region, then split 90 / 5 / 5 into training, validation and test names.
The Real-or-invented quiz and every score in this app use test names only.

### Acknowledgements
The RNN and LSTM cells, backpropagation through time, gradient clipping and sampling follow the
*Sequence Models* course of the **Deep Learning Specialization** by DeepLearning.AI on Coursera (the
"Building a Recurrent Neural Network Step by Step" and "Dinosaurus Island" labs). All rights to the course
materials remain with DeepLearning.AI and Coursera. This project contains no course datasets and is not
affiliated with or endorsed by them.

### Engine
This page is using the **{"RNN" if forge.cell == "rnn" else "LSTM"}**. Switch engines in the sidebar.
""")
