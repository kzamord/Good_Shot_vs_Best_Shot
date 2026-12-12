import nbformat as nbf
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "00_explorer_les_donnees.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 00 — Explorer les données brutes

Lecture simple des 3 sources, **toutes les colonnes visibles** et un échantillon de lignes :

1. **Tracking data** — positions des joueurs et du ballon, 25 images/s (1 fichier par match)
2. **Dynamic events** — 20 tables d'événements (tirs, passes, picks, closeouts…) (1 fichier par match)
3. **Season aggregates** — 3 CSV de stats saison par joueur (tirs, drives, picks), 293 matchs

Astuce : les échantillons sont affichés **transposés** (`.T`) — une ligne par colonne — pour que les tables très larges restent lisibles.
""")

code(r"""
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

import pandas as pd
from IPython.display import Markdown, display

from shotvalue.data import DATA_DIR, game_ids

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 1000)          # les agrégats picks ont ~680 colonnes
pd.set_option("display.max_colwidth", 80)
pd.set_option("display.width", 250)

print("dossier des données :", DATA_DIR)
print("matchs disponibles :", game_ids())
""")

md(r"""
## 0. Les matchs et les effectifs
""")

code(r"""
matches = pd.json_normalize(json.loads((DATA_DIR / "matches.json").read_text(encoding="utf-8")))
matches
""")

code(r"""
GAME_ID = 114243          # ← change de match ici (un des ids ci-dessus)
MATCH_DIR = DATA_DIR / "matches" / str(GAME_ID)

game_data = json.loads((MATCH_DIR / f"{GAME_ID}_game_data.json").read_text(encoding="utf-8"))
print({k: v for k, v in game_data.items() if k not in ("homeTeam", "awayTeam")})
roster = pd.concat([pd.DataFrame(game_data[s]["players"]).assign(team=game_data[s]["teamName"], side=s)
                    for s in ("homeTeam", "awayTeam")], ignore_index=True)
roster
""")

md(r"""
## 1. Tracking data

Une ligne du fichier = une image vidéo. Voici d'abord **une image brute** (format JSON), puis les images mises **à plat** : une ligne par joueur (ou ballon) et par image.

⚠️ Environ la moitié des images sont des temps morts : listes de joueurs vides et ballon `{}`.
""")

code(r"""
N_FRAMES = 50            # nombre d'images avec joueurs à lire
START_AT = 30000         # on saute le début (échauffement, avant-match)

raw = []
with gzip.open(MATCH_DIR / f"{GAME_ID}_tracking_data.jsonl.gz", "rt") as f:
    for i, line in enumerate(f):
        if i < START_AT:
            continue
        fr = json.loads(line)
        if fr["homePlayers"]:
            raw.append(fr)
        if len(raw) >= N_FRAMES:
            break

print(json.dumps(raw[0], indent=1)[:2500], "...")
""")

code(r"""
rows = []
for fr in raw:
    base = {k: fr[k] for k in ("frameIdx", "wallClock", "period", "gameClock", "gameClockStopped", "shotClock")}
    for side in ("homePlayers", "awayPlayers"):
        for p in fr[side]:
            rows.append({**base, "side": side, **{k: v for k, v in p.items() if k != "xyz"},
                         "x": p["xyz"][0], "y": p["xyz"][1], "z": p["xyz"][2]})
    if fr["ball"]:
        b = fr["ball"]
        rows.append({**base, "side": "ball", **{k: v for k, v in b.items() if k != "xyz"},
                     "x": b["xyz"][0], "y": b["xyz"][1], "z": b["xyz"][2]})
tracking = pd.DataFrame(rows).astype({"playerId": "Int64", "isDetected": "Int64"})   # ballon : pas de playerId
print("forme :", tracking.shape)
display(tracking.dtypes.to_frame("type"))
tracking.head(12)
""")

md(r"""
## 2. Dynamic events

Un seul fichier JSON par match, qui contient **20 tables**. D'abord la taille de chaque table, puis pour chacune : ses colonnes et 3 lignes d'exemple.

Les colonnes de chaque table sont documentées dans `opendata-basketball/docs/data_dictionary/<table>.md`.
""")

code(r"""
events = json.loads((MATCH_DIR / f"{GAME_ID}_dynamic_events.json").read_text(encoding="utf-8"))
tables = {name: pd.DataFrame(rows) for name, rows in events.items()}
pd.DataFrame({"lignes": {k: len(v) for k, v in tables.items()},
              "colonnes": {k: v.shape[1] for k, v in tables.items()}})
""")

code(r"""
for name, t in tables.items():
    display(Markdown(f"### `{name}` — {t.shape[0]} lignes × {t.shape[1]} colonnes"))
    if len(t):
        display(t.sample(min(3, len(t)), random_state=0).T)
""")

md(r"""
### Zoom sur une table
Pour regarder une table en entier ou la filtrer, par exemple tous les tirs d'un joueur :
""")

code(r"""
TABLE = "shots"           # ← n'importe quel nom de la liste ci-dessus
tables[TABLE].head(20)
""")

md(r"""
## 3. Season aggregates

3 CSV, une ligne **par joueur et par équipe** sur la saison (293 matchs). Les joueurs transférés ont en plus une ligne `team_name = "total"`.

Ces tables sont très larges (plusieurs centaines de colonnes) : on affiche le nombre de colonnes par famille (préfixe), puis 3 joueurs en transposé.
""")

code(r"""
AGG = {f.stem.replace("acb_", "").replace("aggregates_20252026", ""): pd.read_csv(f)
       for f in sorted((DATA_DIR / "aggregates").glob("*.csv"))}
for name, a in AGG.items():
    families = a.columns.str.extract(r"^([a-z]+)_")[0].fillna("(autre)").value_counts()
    display(Markdown(f"### `{name}` — {a.shape[0]} lignes × {a.shape[1]} colonnes"))
    display(families.rename("nb colonnes").to_frame().T)
""")

code(r"""
AGG_NAME = "shots"        # ← "shots", "drives" ou "picks"
a = AGG[AGG_NAME]
a[a.team_name != "total"].nlargest(3, "games_played").T
""")

md(r"""
### Chercher une colonne
Avec des centaines de colonnes, le plus simple est de chercher par mot-clé :
""")

code(r"""
MOT_CLE = "corner"        # ← ex. "contested", "catch", "pick", "drive"
for name, a in AGG.items():
    cols = [c for c in a.columns if MOT_CLE in c]
    if cols:
        print(f"{name} ({len(cols)}) : {cols}")
""")

md(r"""
## Et ensuite ?
- Documentation de chaque colonne : `opendata-basketball/docs/data_dictionary/` (événements, tracking) et `docs/aggregates_columns.md` (agrégats).
- Les notebooks **01** (modèle de points attendus) et **02** (good shot vs best shot) utilisent ces mêmes tables via `src/shotvalue/`.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                "language_info": {"name": "python"}})
nbf.write(nb, OUT)
print("written", OUT)
