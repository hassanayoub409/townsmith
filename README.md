# Townsmith

**Believable place names for worlds that don't exist yet.** A character-level recurrent neural network, written
from scratch in NumPy, learned from 142,000 real towns and villages how places sound in 15 regions. Writers, game designers and
map makers can use it to invent names that sound right, check a name they already have, and see which letters
give it away.

![Townsmith in action: forging Japanese, Finnish and Welsh-Japanese names, sound-checking famous fictional places, the quiz and the scorecard](assets/demo.gif)

## The problem

Every fantasy novel, tabletop campaign and strategy game needs dozens of place names, and they have to *sound* like
somewhere. A village in a story set in the Scottish Highlands should sound Scottish; a port in an invented Nordic
kingdom shouldn't sound like a Tuscan hill town. Most name generators glue random syllables together and can't tell
you whether a result sounds Welsh, Finnish or nothing at all.

Townsmith learns the spelling patterns of real places instead, and uses one model for four jobs:

| Tab | What it does |
|---|---|
| **Forge names** | Invent names for a region, or a blend of two ("70% Welsh, 30% Japanese"). Optional starting letters, length, one-word names and a style setting from *Classic* to *Wild*. Each name shows how typical it is next to real places, and real places are flagged with a map link. Save favourites and download the list. |
| **Sound check** | Type any name, from your manuscript or a famous book, to see which region it sounds like (calibrated probabilities), a letter-by-letter surprise map, and advice: *"After **Winter**, 'f' is a surprise. English names usually continue with…"* |
| **Real or invented?** | A 10-round quiz: is this a real town the model never saw, or one the RNN invented? An honest test of how convincing the names are. |
| **Inside the RNN** | Step through a name letter by letter to see the next-letter predictions and the hidden state; names from different stages of training; learning curves, a confusion matrix and the full scorecard against an n-gram baseline. |

## Results

Measured on **7,921 real names the models never saw** (the test split; nothing was trained or tuned on it).

| Model | Numbers stored | Bits per letter (lower is better) | Right region | Right region in top 3 | Samples that copy a training name (lower is better) |
|---|---:|---:|---:|---:|---:|
| **LSTM**, 256 units (app default) | 368,198 | 2.603 | 84.4% | 95.6% | 3.8% |
| Plain RNN, 512 units | 342,086 | 2.732 | 82.1% | 94.4% | 2.8% |
| 6-gram counts (tuned baseline) | 1,501,648 | **2.593** | **86.3%** | 96.0% | 8.7% |
| Guessing uniformly | | 6.13 | 6.7% | 20.0% | |

*Bits per letter* is the model's average surprise at each next letter of a real name, including where the name
ends. Lower is better.

## Screenshots

| | |
|---|---|
| ![Forge names: Welsh-sounding names with how typical each one is](assets/forge.png) | ![Sound check: Llareggub sounds 94% Welsh](assets/sound-check.png) |
| ![Real or invented quiz](assets/quiz.png) | ![Names at different training epochs and learning curves](assets/learn.png) |

![Scorecard: models against the n-gram baseline, confusion matrix and per-region predictability](assets/scorecard.png)

## Get it running

The trained models (`models/`) and the cleaned dataset (`data/places.csv.gz`) are included, so no training is
needed.

```bash
git clone https://github.com/hassanayoub409/townsmith.git
cd townsmith
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Python 3.11 or newer (NumPy 2.4 and pandas 3 need it). The app needs only NumPy, pandas, Streamlit and Altair; there is no deep-learning
framework anywhere in the project.

## Rebuild everything from scratch

```bash
python scripts/prepare_data.py      # downloads GeoNames (~300 MB of zips), writes data/places.csv.gz
python scripts/train.py             # trains both networks and the baseline, writes models/
python scripts/train.py --epochs 1 --limit 3000 --out /tmp/smoke    # 1-minute smoke test
```

Training took about an hour per network on a 2014 quad-core laptop CPU, with the two run in parallel. Or run `notebooks/train_on_colab.ipynb` on Google Colab, which does the same and
downloads the files at the end.

Tests: `pip install -r requirements-dev.txt && python -m pytest -q`

## Project structure

```
app.py                      Streamlit entry point: page, sidebar, tabs
townsmith/
  cells.py                  RNN and LSTM cells: forward and backward passes (NumPy)
  model.py                  Region-conditioned character model: batches, BPTT, sampling, scoring, save/load
  training.py               Gradient clipping, Adam, length-bucketed batches, training loop, calibration
  ngram.py                  Count-based n-gram baseline
  forge.py                  What the app asks of a model: invent, sound check, letter report, quiz items
  charset.py                Alphabet, text normalisation, display capitalisation
  regions.py                The 15 regions and their GeoNames codes
  paths.py
ui/
  forge_tab.py  sound_tab.py  quiz_tab.py  inside_tab.py  about_tab.py
  charts.py                 Altair charts
  components.py             Name cards, letter tiles, stat tiles (HTML)
  theme.py                  Colours and stylesheet
scripts/
  prepare_data.py           GeoNames download and cleaning
  train.py                  Training and evaluation, writes models/results.json
notebooks/train_on_colab.ipynb
data/places.csv.gz          158k cleaned names with coordinates and train/val/test split
models/                     rnn.npz, lstm.npz, results.json
tests/                      Gradient checks, model, baseline and app-logic tests
assets/                     Demo GIF and screenshots used in this README
```

## Limitations

- It learns **spelling, not pronunciation or meaning**. It knows *Llan-* is a common Welsh start, not that it
  means "church".
- GeoNames mixes towns with hamlets, farms and districts, so some patterns (Hungarian *-puszta*, *-major*) are
  over-represented compared with what a reader thinks of as a town.
- Latin script only: Japanese names are romanised, and some Turkish letters are kept as their own symbols.
- Close regions overlap (Scotland, England and Ireland share many English-language names), and the scores say so.
- An invented name can still mean something unfortunate in a real language. Check before printing it on a map.

## Data and acknowledgements

- Place names: [GeoNames](https://www.geonames.org/), licensed under
  [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). `data/places.csv.gz` is a
  cleaned subset (name, coordinates, region, split).
- The methods, including the RNN and LSTM cells, backpropagation through time, gradient clipping and character-level
  sampling, were learned in the *Sequence Models* course of the
  [Deep Learning Specialization](https://www.coursera.org/specializations/deep-learning) by DeepLearning.AI on
  Coursera (the *Building a Recurrent Neural Network Step by Step* and *Dinosaurus Island* labs). This project
  applies them to a new problem with new data; it contains no course notebooks, datasets or other course materials.
  All rights to the course materials remain with DeepLearning.AI and Coursera. This project is not affiliated with
  or endorsed by them.

## License

Code: MIT, see [LICENSE](LICENSE). Data: CC BY 4.0, from GeoNames.
