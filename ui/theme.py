"""Colours and the page stylesheet. The four brand colours are the only hues; everything else is neutral."""
GREEN, YELLOW, AMBER, RED = "#4F7D32", "#FFD16A", "#F5B52E", "#D9361E"
INK, MUTED, LINE, PAPER, CARD, GREY = "#1F2A1A", "#6B6A5E", "#E6E0D0", "#FBF8F1", "#FFFFFF", "#D8D3C4"

# Surprise of a letter in bits -> tile colour. Low surprise stays paper-white, high surprise turns red.
SURPRISE_STOPS = [(0.0, "#FFFFFF"), (2.0, YELLOW), (4.5, AMBER), (7.0, RED)]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,700&display=swap');

.stApp {{ background: {PAPER}; }}
h1, h2, h3, .ts-display {{ font-family: 'Fraunces', Georgia, serif !important; color: {INK}; letter-spacing: -0.01em; }}
.block-container {{ padding-top: 2.2rem; max-width: 1240px; }}

.ts-hero {{ display: flex; align-items: flex-end; justify-content: space-between; gap: 1.5rem; flex-wrap: wrap;
            border-bottom: 2px solid {INK}; padding-bottom: .8rem; margin-bottom: 1.2rem; }}
.ts-hero h1 {{ font-size: 3rem; margin: 0; line-height: 1; }}
.ts-hero .tag {{ color: {MUTED}; font-size: 1.05rem; margin-top: .45rem; max-width: 46rem; }}
.ts-hero .stats {{ display: flex; gap: 1.4rem; }}
.ts-stat b {{ display: block; font-family: 'Fraunces', serif; font-size: 1.6rem; color: {GREEN}; line-height: 1.1; }}
.ts-stat span {{ font-size: .78rem; color: {MUTED}; text-transform: uppercase; letter-spacing: .06em; }}

.ts-step {{ display: inline-flex; align-items: center; gap: .5rem; font-weight: 600; color: {INK}; margin: .2rem 0 .6rem; }}
.ts-step i {{ font-style: normal; background: {GREEN}; color: white; border-radius: 50%; width: 1.55rem; height: 1.55rem;
             display: inline-flex; align-items: center; justify-content: center; font-size: .85rem; }}
.ts-muted {{ color: {MUTED}; font-size: .9rem; }}

.ts-card {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 10px; padding: .85rem 1rem .75rem;
            border-top: 4px solid {AMBER}; height: 100%; }}
.ts-card.real {{ border-top-color: {GREY}; }}
.ts-name {{ font-family: 'Fraunces', Georgia, serif; font-size: 1.32rem; font-weight: 700; color: {INK};
            line-height: 1.15; overflow-wrap: break-word; hyphens: auto; }}
.ts-meter {{ margin-top: .5rem; }}
.ts-meter .lbl {{ font-size: .76rem; color: {MUTED}; display: flex; justify-content: space-between; }}
.ts-meter .bar {{ height: 6px; background: #EFEADD; border-radius: 3px; overflow: hidden; margin-top: 2px; }}
.ts-meter .bar div {{ height: 100%; background: {GREEN}; border-radius: 3px; }}
.ts-pill {{ display: inline-block; font-size: .72rem; font-weight: 600; padding: .1rem .5rem; border-radius: 999px;
            background: {YELLOW}; color: {INK}; margin-top: .45rem; text-decoration: none; }}
.ts-pill.warn {{ background: #FBE3DE; color: #8E2312; }}

.ts-tiles {{ display: flex; flex-wrap: wrap; gap: 4px; margin: .4rem 0 .2rem; }}
.ts-tile {{ min-width: 2.6rem; padding: .35rem .3rem .25rem; border-radius: 6px; text-align: center; border: 1px solid {LINE}; }}
.ts-tile .ch {{ font-family: 'Fraunces', serif; font-size: 1.5rem; font-weight: 700; color: {INK}; line-height: 1.1; }}
.ts-tile .b {{ font-size: .7rem; color: {INK}; opacity: .8; }}
.ts-tile.end .ch {{ font-size: .95rem; font-family: inherit; padding: .32rem 0; }}
.ts-scale {{ display: flex; align-items: center; gap: .5rem; font-size: .75rem; color: {MUTED}; }}
.ts-scale .grad {{ width: 160px; height: 10px; border-radius: 5px; border: 1px solid {LINE};
                   background: linear-gradient(90deg, #FFFFFF 0%, {YELLOW} 29%, {AMBER} 64%, {RED} 100%); }}

.ts-verdict {{ font-family: 'Fraunces', serif; font-size: 1.45rem; color: {INK}; line-height: 1.2; }}
.ts-verdict small {{ display: block; font-family: inherit; font-size: .95rem; color: {MUTED}; }}
.ts-quizname {{ font-family: 'Fraunces', Georgia, serif; font-size: 3rem; font-weight: 700; color: {INK};
               text-align: center; padding: 1.6rem .5rem 1.2rem; background: {CARD}; border: 1px solid {LINE};
               border-radius: 12px; border-top: 5px solid {AMBER}; }}
.ts-result {{ border-radius: 10px; padding: .8rem 1rem; margin-top: .6rem; border: 1px solid {LINE}; background: {CARD}; }}
.ts-result.ok {{ border-left: 6px solid {GREEN}; }}
.ts-result.no {{ border-left: 6px solid {RED}; }}

.ts-kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: .7rem; margin: .4rem 0 1rem; }}
.ts-kpi {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 10px; padding: .7rem .9rem; }}
.ts-kpi b {{ display: block; font-family: 'Fraunces', serif; font-size: 1.7rem; color: {INK}; }}
.ts-kpi span {{ font-size: .8rem; color: {MUTED}; }}
.ts-epochs {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .6rem; }}
.ts-epochs > div {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 8px; padding: .6rem .8rem; }}
.ts-epochs .lbl {{ margin: 0 0 .3rem; font-size: .78rem; color: {MUTED}; text-transform: uppercase; letter-spacing: .05em; }}
.ts-epochs p {{ margin: 0; font-family: 'Fraunces', serif; font-size: 1.02rem; line-height: 1.45; }}

.stMarkdown a {{ color: {GREEN}; }}
div[data-testid="stTabs"] button p {{ font-size: 1.02rem; font-weight: 600; }}
.stButton > button[kind="primary"] {{ background: {GREEN}; border-color: {GREEN}; }}
.stButton > button[kind="primary"]:hover {{ background: #3F6828; border-color: #3F6828; }}
</style>
"""
