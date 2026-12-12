import nbformat as nbf
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "10_outil_coach_video.ipynb"
cells = []
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from units import metres  # noqa: E402  (pieds -> pieds + mètres dans le texte)
md = lambda s: cells.append(nbf.v4.new_markdown_cell(metres(s.strip())))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 10 — L'outil du coach vidéo : l'index d'un match

Pour chaque match, **toutes les actions numérotées dans l'ordre**, avec :
- **quand** : quart-temps, horloge, minute de jeu, **position dans la vidéo de diffusion** (SkillCorner donne le temps écoulé depuis le début de la vidéo), score au moment de l'action ;
- **quoi** : équipe en attaque, contexte (attaque placée, transition, rebond offensif), **build-up offensif**, **défense** (individuelle / avec switchs) et ses **réponses** (couvertures) ;
- **comment ça finit** : tir (type, case de l'échiquier, réussi ou non), perte de balle, faute ;
- **le verdict** de décision : bon choix, passe meilleure (vers qui), tir trop tôt, excellent choix ;
- **★ actions clés** : passes manquées, tirs trop tôt, excellents choix, pertes de balle — chacune avec son **replay** (MP4 avec pause) : « en direct » (valeur des options) pour les tirs, replay simple pour les pertes.

Sorties dans `matchs/<gameId>/` : **`index_video.html`** (filtres + vidéos, à ouvrir dans le navigateur) et **`index_video.xlsx`** (filtrable).
""")

code(r"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

import joblib
import pandas as pd
from IPython.display import display

from shotvalue import animate, data, live, model as xm, options, report, sequences as sq, tracking

ROOT = Path.cwd().parent
shots = data.load_shots()
signs = tracking.orientation_signs(shots, tracking.frames_for_shots(shots))
skill = data.season_zone_skill()
bundle, foul = xm.load(ROOT / "models" / "xfg_portable.joblib"), xm.load(ROOT / "models" / "foul.joblib")
RISK = joblib.load(ROOT / "models" / "turnover.joblib")["model"]
cont, _ = options.continuation_curve(sq.chance_outcomes(shots).points_attendus)
dec = pd.read_parquet(ROOT / "cache" / "decisions.parquet")
S, CH = shots.set_index("id"), data.load_table("chances").set_index("id")
r = data.load_rosters()
r["playerId"] = r.playerId.map(lambda q: data.canonical_ids().get(q, q))
NAMES = r.drop_duplicates("playerId").set_index("playerId").name.to_dict()
pd.DataFrame([{"gameId": g, "match": f"{m.home} – {m.away}"} for g, m in
              ((g, pd.Series(report.match_index(g, shots, dec)[1])) for g in data.game_ids())])
""")

code(r"""
def sign_of(gid, period, team):
    sg = signs[(signs.gameId == gid) & (signs.period == period) & (signs.offTeamId == team)].sign
    return int(sg.iloc[0]) if len(sg) else 1

def clip_for(row, out_dir):
    path = out_dir / f"action_{row['#']:03d}.mp4"
    if path.exists():
        return path
    c = CH.loc[row.chanceId]
    sign = sign_of(c.gameId, c.period, c.offTeamId)
    if row.shotId and row["Key action"] != "★ turnover":
        s = S.loc[row.shotId]
        start, end = int(max(c.startFrame, s.startFrame - 8 * 25)), int(s.startFrame + 12)
        rv = dec.xpts_pris_sk.get(row.shotId)
        tl, fr = live.option_timeline(s, c, sign, skill, bundle, foul, RISK, cont, start, end,
                                      release_value=None if rv is None or rv != rv else float(rv))
        jer = fr.drop_duplicates("playerId").set_index("playerId").jersey.to_dict()
        title = f"Chance {row['#']} · {row['Quarter']} {row['Clock']} · {row['Player']} — {row['Verdict']}"
        live.animate_live(s, c, sign, tl, fr, title, jer, NAMES, path=path, formats=("mp4",))
    else:
        start, end = int(max(c.startFrame, c.endFrame - 10 * 25)), int(c.endFrame + 12)
        title = f"Chance {row['#']} · {row['Quarter']} {row['Clock']} · {row['Offense']} — {row['Outcome']}"
        animate.replay_window(c.gameId, start, end, c.offTeamId, sign, [(int(c.endFrame), row["Outcome"])], title,
                              path.with_suffix(".gif"), formats=("mp4",))
    return path

def build_match(game_id, with_clips=True):
    idx, meta = report.match_index(game_id, shots, dec)
    out = ROOT / "matchs" / str(game_id)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    clips = {}
    if with_clips:
        for _, row in idx[idx["Key action"] != ""].iterrows():
            p = clip_for(row, out / "clips")
            if p.stat().st_size < 10_000:          # no tracking for this play (gap in the data): no replay
                p.unlink()
                continue
            clips[row["#"]] = f"clips/{p.name}"
    report.write_html(idx, meta, out / "index_video.html", clips)
    report.write_excel(idx, meta, out / "index_video.xlsx")
    print(f"{meta['home']} – {meta['away']} : {len(idx)} actions, {len(clips)} replays → {out / 'index_video.html'}")
    return idx

GAME_ID = 114243            # ← un match de la liste ci-dessus
idx = build_match(GAME_ID)
idx[idx["Key action"] != ""][report.VISIBLE].head(15)
""")

md(r"""
## Tous les matchs
Compte ≈ 30 s par replay d'action clé (≈ 50 par match) : environ 25 minutes par match. Mettre `TOUS = True` pour lancer les 10 matchs.
""")

code(r"""
TOUS = False
if TOUS:
    for g in data.game_ids():
        build_match(g)
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                "language_info": {"name": "python"}})
nbf.write(nb, OUT)
print("written", OUT)
