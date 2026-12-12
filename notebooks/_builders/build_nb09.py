import nbformat as nbf
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "09_replay_en_direct.ipynb"
cells = []
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from units import metres  # noqa: E402  (pieds -> pieds + mètres dans le texte)
md = lambda s: cells.append(nbf.v4.new_markdown_cell(metres(s.strip())))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 09 — Le replay « en direct » : la valeur de chaque option, instant après instant

Le cœur visuel du projet (et de la vidéo d'une minute). Pendant que l'action se déroule :
- **sur le terrain** : chaque attaquant est coloré par la valeur d'une passe vers lui (points attendus, défense cinématique, lancers francs et **risque de perte** compris) ;
- **à droite** : les options du porteur du ballon — **tirer**, **garder le ballon** (valeur de continuation selon le temps restant), **passer** à chacun — la meilleure encadrée.

Tout vient des notebooks précédents : modèle de tir (01), défense cinématique (04), lancers francs (01 §4 bis), garder le ballon (02 §4 bis), risque de perte (08).

Avant le tir, la valeur « tirer » du porteur vient de notre modèle (le tir est hypothétique) ; **au moment du tir réel**, c'est la valeur SkillCorner (`shotQuality` + lancers francs), plus précise — la même qu'au notebook 02.

Trois clips qui racontent les trois cas de l'idée A : un **bon tir**, un tir alors qu'une **passe valait mieux**, un tir **trop tôt**.
""")

code(r"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

import joblib
import matplotlib
import numpy as np
import pandas as pd
from IPython.display import Image, display

from shotvalue import animate, data, live, model as xm, options, sequences as sq, tracking

ROOT = Path.cwd().parent
OUT_DIR = ROOT / "figures" / "replays" / "en_direct"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REFAIRE = False          # ← True pour regénérer un GIF déjà présent

shots = data.load_shots()
signs = tracking.orientation_signs(shots, tracking.frames_for_shots(shots))
skill = data.season_zone_skill()
bundle, foul = xm.load(ROOT / "models" / "xfg_portable.joblib"), xm.load(ROOT / "models" / "foul.joblib")
RISK = joblib.load(ROOT / "models" / "turnover.joblib")["model"]
cont, _ = options.continuation_curve(sq.chance_outcomes(shots).points_attendus)
S, CH = shots.set_index("id"), data.load_table("chances").set_index("id")
dec = pd.read_parquet(ROOT / "cache" / "decisions.parquet")          # résultats du notebook 02
r = data.load_rosters()
r["playerId"] = r.playerId.map(lambda q: data.canonical_ids().get(q, q))
NAMES = r.drop_duplicates("playerId").set_index("playerId").name.to_dict()
""")

code(r"""
def replay_live(shot_id, seconds_before=8, name=None):
    s, = [S.loc[shot_id]]
    c = CH.loc[s.chanceId]
    sg = signs[(signs.gameId == s.gameId) & (signs.period == s.period) & (signs.offTeamId == s.offTeamId)].sign
    sign = int(sg.iloc[0]) if len(sg) else 1
    start, end = int(max(c.startFrame, s.startFrame - seconds_before * 25)), int(s.startFrame + 12)
    rv = dec.xpts_pris_sk.get(shot_id)          # au moment du tir réel : valeur SkillCorner (notebook 02)
    tl, fr = live.option_timeline(s, c, sign, skill, bundle, foul, RISK, cont, start, end,
                                  release_value=None if rv is None or rv != rv else float(rv))
    last = tl[tl.frame == tl.frame.max()]
    jer = fr.drop_duplicates("playerId").set_index("playerId").jersey.to_dict()
    tir = last[last.role == "shooter"].valeur.iloc[0]
    mates = last[last.role == "off"].dropna(subset=["valeur"])
    best_pass = mates.loc[mates.valeur.idxmax()] if len(mates) else None
    garder = last.garder.iloc[0]
    # textes affichés DANS la vidéo : en anglais (jury international)
    if best_pass is not None and best_pass.valeur > max(tir, garder) + 0.2:
        verdict = f"a pass to #{jer.get(best_pass.playerId, '?')} was worth {best_pass.valeur:.2f} vs {tir:.2f} for the shot"
    elif garder > tir + 0.2:
        verdict = f"too early: keeping the ball was worth {garder:.2f} vs {tir:.2f}"
    else:
        verdict = f"good choice: the shot ({tir:.2f}) was the best option"
    title = (f"{NAMES.get(s.shooterId, '?')} · {s.complexShotType} {'made' if s.outcome else 'missed'} — {verdict}")
    path = OUT_DIR / f"{name or shot_id}.gif"
    if REFAIRE or not path.exists() or not path.with_suffix(".mp4").exists():
        live.animate_live(s, c, sign, tl, fr, title, jer, NAMES, path=path)     # GIF + MP4
    return path, verdict

clips = {
    "1_bon_choix": "shot-114243-4-142",                                  # Benitez, corner 3
    "2_passe_meilleure": dec[(dec.n_detected == 10) & (dec.shotClock > 4)].assign(d=lambda t: t[["xpts_pris", "xpts_pris_modele"]].max(axis=1) - t.meilleure_option)
                            .sort_values("d").index[0],          # passe meilleure selon notre modèle ET selon SkillCorner
    "3_trop_tot": dec[(dec.n_detected == 10) & dec.trop_tot].assign(d=lambda t: t.xpts_pris_sk - t.garder)
                     .sort_values("d").index[1],
}
rows = []
for name, sid in clips.items():
    path, verdict = replay_live(sid, name=name)
    rows.append({"clip": name, "tir": sid, "verdict": verdict, "gif": path.name})
    print(name, "·", verdict)
animate.write_gallery([{"gif": r_["gif"], "video": r_["gif"].replace(".gif", ".mp4"), "heading": r_["clip"].replace("_", " "),
                        "lines": [r_["verdict"]]} for r_ in rows],
                      OUT_DIR, "Live replays: the value of every option, moment by moment",
                      "Court: attackers coloured by the value of a pass to them. Panel: the ball handler's options "
                      "(shoot, keep the ball, pass), the best one outlined.")
pd.DataFrame(rows)
""")

md(r"""
Chaque replay existe en **GIF** (pour le README) et en **MP4** (lecture / **pause** / avance image par image, et pour le montage de la vidéo). Ci-dessous, le lecteur vidéo : clique sur pause pour figer l'action.
""")

code(r"""
from IPython.display import Video
CLIP = "1_bon_choix"          # ← "2_passe_meilleure" ou "3_trop_tot"
Video(f"../figures/replays/en_direct/{CLIP}.mp4", width=900, html_attributes="controls loop muted")
""")

md(r"""
## À toi de jouer
`replay_live("shot-…")` rejoue n'importe quel tir (ids dans `dec.index`). Quelques idées :
- `dec.sort_values("ecart").index[:5]` → les tirs où une passe valait le plus ;
- `dec[dec.trop_tot].index[:5]` → des tirs trop tôt ;
- `dec.sort_values("ecart", ascending=False).index[:5]` → les meilleurs choix.

Galerie avec lecteurs vidéo (pause, avance) : `figures/replays/en_direct/index.html`.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                "language_info": {"name": "python"}})
nbf.write(nb, OUT)
print("written", OUT)
