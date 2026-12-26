"""Small HTML building blocks rendered with st.markdown(..., unsafe_allow_html=True)."""
from html import escape
from typing import List

from townsmith.forge import Invented
from townsmith.regions import BY_CODE

from .theme import SURPRISE_STOPS


def step(n: int, text: str) -> str:
    return f'<div class="ts-step"><i>{n}</i>{escape(text)}</div>'


def _hex(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def surprise_colour(bits: float) -> str:
    """Piecewise-linear interpolation along SURPRISE_STOPS."""
    stops = SURPRISE_STOPS
    if bits <= stops[0][0]:
        return stops[0][1]
    for (b0, c0), (b1, c1) in zip(stops, stops[1:]):
        if bits <= b1:
            f = (bits - b0) / (b1 - b0)
            rgb = [round(x + f * (y - x)) for x, y in zip(_hex(c0), _hex(c1))]
            return "#%02X%02X%02X" % tuple(rgb)
    return stops[-1][1]


def meter(label: str, pct: float) -> str:
    pct = max(0.0, min(100.0, pct))
    return (f'<div class="ts-meter"><div class="lbl"><span>{escape(label)}</span><span>{pct:.0f}%</span></div>'
            f'<div class="bar"><div style="width:{pct:.0f}%"></div></div></div>')


def name_card(item: Invented) -> str:
    meters = "".join(meter(f"Typical {BY_CODE[r].adjective} name", p) for r, p in item.typicality.items())
    real = ""
    if item.real:
        places = item.real[:2]
        links = " ".join(f'<a class="ts-pill" href="{p.map_url}" target="_blank" title="{escape(p.display)}">'
                         f'Real place in {escape(BY_CODE[p.region].name)}</a>' for p in places)
        real = f"<div>{links}</div>"
    cls = "ts-card real" if item.real else "ts-card"
    return f'<div class="{cls}"><div class="ts-name">{escape(item.display)}</div>{meters}{real}</div>'


def letter_tiles(rows: List[dict]) -> str:
    """One tile per letter, coloured by surprise and labelled with its bits (so colour is never the only cue)."""
    tiles = []
    for r in rows:
        end = r["char"] == "\n"
        ch = "end" if end else ("␣" if r["char"] == " " else escape(r["char"]))
        expected = ", ".join(f"{'end' if c == chr(10) else ('space' if c == ' ' else c)} {p:.0%}"
                             for c, p in r["expected"])
        tip = f"p = {r['prob']:.1%}. Expected: {expected}"
        tiles.append(f'<div class="ts-tile{" end" if end else ""}" style="background:{surprise_colour(r["bits"])}" '
                     f'title="{escape(tip)}"><div class="ch">{ch}</div><div class="b">{r["bits"]:.1f}</div></div>')
    scale = ('<div class="ts-scale"><span>expected</span><div class="grad"></div><span>surprising</span>'
             '<span>· number = surprise in bits (hover a letter for what the model expected)</span></div>')
    return f'<div class="ts-tiles">{"".join(tiles)}</div>{scale}'


def kpis(items) -> str:
    return '<div class="ts-kpis">' + "".join(
        f'<div class="ts-kpi"><b>{escape(v)}</b><span>{escape(k)}</span></div>' for k, v in items) + "</div>"
