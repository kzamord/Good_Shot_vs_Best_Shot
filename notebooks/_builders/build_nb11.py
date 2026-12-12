import nbformat as nbf
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "11_popovich_vs_dantoni.ipynb"
cells = []
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from units import metres  # noqa: E402  (pieds -> pieds + mètres dans le texte)
md = lambda s: cells.append(nbf.v4.new_markdown_cell(metres(s.strip())))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 11 — Popovich vs D'Antoni : qu'est-ce qu'un bon tir ?

Deux écoles :
- **Popovich** : le bon tir est celui qui a **le plus de chances de rentrer** (« pass up a good shot for a great shot »).
- **D'Antoni** : le bon tir est celui qui **rapporte le plus de points** en moyenne : des 3 pts et des tirs au cercle, pas de mi-distance.

Les deux se rejoignent souvent (un layup seul est le tir le plus probable **et** le plus rentable), mais pas toujours : un mi-distance à 37 % rentre plus souvent qu'un 3 pts à 35 %… et rapporte 0,3 point de moins.

**Ce notebook :**
1. la saison entière (327 matchs, agrégats SkillCorner) : le pourcentage contre la rentabilité, par zone et par équipe ;
2. les 10 matchs suivis : à chaque tir, l'option « Popovich » (la plus probable) et l'option « D'Antoni » (la plus rentable) parmi **tirer** et **passer à chacun des 4 coéquipiers** — sont-elles les mêmes ? laquelle le tireur a-t-il prise ? laquelle a marqué le plus ?

Définitions (mêmes options et même modèle que le notebook 02, risque de perte de la passe compris) :
- **probabilité de marquer** d'une option = (1 − risque de perte) × probabilité de réussite du tir ;
- **points attendus** d'une option = (1 − risque de perte) × (réussite × valeur du tir + lancers francs provoqués).
""")

code(r"""
import sys
from pathlib import Path

ROOT = Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shotvalue import arrival, data, features, model as xm, options, tracking, turnovers as TO
from shotvalue.io import save_fig

pd.set_option("display.precision", 3)
INK, MUTED, BLUE, RED, GRAY, GOLD = "#2b2a28", "#6b6a66", "#256abf", "#b3261e", "#b4b2ac", "#c98a00"
plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": GRAY,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
FIG = ROOT / "figures"
""")

md(r"""
## 1. La saison entière : pourcentage contre rentabilité

Agrégats SkillCorner de la saison ACB 2025-26 (327 matchs). Points par tir = paniers × valeur / tentatives (sans les lancers francs, que les agrégats ne rattachent pas à une zone).
""")

code(r"""
agg = pd.read_csv(data.DATA_DIR / "aggregates" / "acb_shotsaggregates_20252026.csv")
teams = agg[agg.team_name != "total"]
ZONES = {"restricted_area": ("Près du cercle", 2), "paint_non_ra": ("Raquette", 2), "mid_range": ("Mi-distance", 2),
         "corner_3": ("3 pts du coin", 3), "above_break_3": ("3 pts aile / face", 3)}
season = pd.DataFrame([{"zone": lab, "valeur": v, "tirs": teams[f"zone_{z}_attempts"].sum(),
                        "paniers": teams[f"zone_{z}_mades"].sum()} for z, (lab, v) in ZONES.items()]).set_index("zone")
season["réussite"] = season.paniers / season.tirs
season["points_par_tir"] = season.réussite * season.valeur
season["rang_Popovich"] = season.réussite.rank(ascending=False).astype(int)
season["rang_DAntoni"] = season.points_par_tir.rank(ascending=False).astype(int)
season
""")

code(r"""
fig, ax = plt.subplots(figsize=(8.5, 5.2))
p = np.linspace(0.25, 0.7, 50)
ax.plot(p, 2 * p, color=GRAY, ls="--", lw=1)
ax.plot(p, 3 * p, color=GRAY, ls="--", lw=1)
ax.text(0.69, 1.40, "tir à 2 pts", color=MUTED, fontsize=9, ha="right", va="bottom")
ax.text(0.47, 1.41, "tir à 3 pts", color=MUTED, fontsize=9, ha="right", va="bottom")
for z, r in season.iterrows():
    c = BLUE if r.valeur == 3 else RED
    ax.scatter(r.réussite, r.points_par_tir, s=r.tirs / 25, color=c, alpha=0.85, edgecolor="white", zorder=3)
    ax.annotate(f"{z}\n{r.réussite:.0%} · {r.points_par_tir:.2f} pt", (r.réussite, r.points_par_tir),
                xytext=(9, -4), textcoords="offset points", fontsize=9, color=INK, va="top")
ax.set(xlim=(0.25, 0.72), ylim=(0.6, 1.45),
       xlabel="← moins probable        réussite (l'œil de Popovich)        plus probable →",
       ylabel="points par tir (l'œil de D'Antoni)")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_title("Qu'est-ce qu'un bon tir ? Liga ACB 2025-26, 327 matchs", loc="left", color=INK, fontweight="bold")
fig.tight_layout()
save_fig(fig, FIG / "16_popovich_vs_dantoni.png", dpi=160)
""")

md(r"""
**Lecture** : de gauche à droite, le classement de Popovich ; de bas en haut, celui de D'Antoni. Le **mi-distance** est mieux placé que les 3 pts à l'horizontale (il rentre plus souvent) mais tout en bas à la verticale : c'est le tir le moins rentable du basket. La taille des points = le nombre de tirs.

### Les équipes jouent-elles « D'Antoni » ?
Part des tirs pris au cercle ou à 3 pts (les deux zones rentables) contre points par tir, équipe par équipe sur la saison.
""")

code(r"""
T = teams.groupby("team_name")[[f"zone_{z}_{k}" for z in ZONES for k in ("attempts", "mades")]].sum()
att = sum(T[f"zone_{z}_attempts"] for z in ZONES)
T["part_cercle_ou_3"] = (T.zone_restricted_area_attempts + T.zone_corner_3_attempts + T.zone_above_break_3_attempts) / att
T["part_mi_distance"] = T.zone_mid_range_attempts / att
T["réussite"] = sum(T[f"zone_{z}_mades"] for z in ZONES) / att
T["points_par_tir"] = sum(T[f"zone_{z}_mades"] * v for z, (_, v) in ZONES.items()) / att
T["tirs"] = att
tt = T[["tirs", "part_cercle_ou_3", "part_mi_distance", "réussite", "points_par_tir"]].sort_values("points_par_tir", ascending=False)
r_d = np.corrcoef(tt.part_cercle_ou_3, tt.points_par_tir)[0, 1]
r_p = np.corrcoef(tt.réussite, tt.points_par_tir)[0, 1]
print(f"{len(tt)} équipes · corrélation avec les points par tir : part cercle ou 3 pts r = {r_d:.2f} · réussite r = {r_p:.2f}")
tt
""")

md(r"""
**Lecture** : en ACB, **toutes les équipes jouent déjà « D'Antoni »** : 59 à 70 % de leurs tirs au cercle ou à 3 pts, 8 à 16 % seulement à mi-distance. Le choix des zones varie trop peu d'une équipe à l'autre pour expliquer leurs écarts (corrélation ≈ 0). Ce qui sépare Barcelone (1,20 pt par tir) de Manresa (1,03), c'est **la réussite** (corrélation 0,94 ; en partie mécanique, puisque les points par tir sont la réussite × la valeur moyenne). Autrement dit, le mix de zones est réglé : la différence se joue sur **la qualité de chaque tir pris** dans chaque possession. C'est exactement ce que mesure le reste du projet.
""")

md(r"""
## 2. Les 10 matchs suivis : à chaque tir, l'option Popovich et l'option D'Antoni

On reprend exactement les options du notebook 02 (tir pris + passe à chacun des coéquipiers à portée de tir, défense qui se replace pendant la passe, risque d'interception).
""")

code(r"""
shots = data.load_shots()
frames = tracking.frames_for_shots(shots)
signs = tracking.orientation_signs(shots, frames)
pos = features.release_positions(shots, frames, signs)
skill = data.season_zone_skill()
rosters = data.load_rosters()
team_name = rosters.drop_duplicates("teamId").set_index("teamId").teamName
bundle = xm.load(ROOT / "models" / "xfg_portable.joblib")
foul = xm.load(ROOT / "models" / "foul.joblib")
RISK = joblib.load(ROOT / "models" / "turnover.joblib")

p = data.load_table("passes")
p = p[(p.complete == True) & (p.endFrame > p.startFrame) & (p.distance > 8)]
PASS_SPEED = float((p.distance / ((p.endFrame - p.startFrame) / tracking.FPS)).median())
CATCH_TIME = float(shots[shots.catchAndShoot == True].releaseTime.median())
MAX_DIST = 28.5

c = options.candidate_features(pos, skill, shots[["id", "shotClock"]].rename(columns={"id": "shotId"}))
c = TO.add_risk(c, pos, RISK["model"])
c = options.apply_kinematic(c, pos, skill, PASS_SPEED, CATCH_TIME, dict(arrival.PARAMS))
c["xfg"] = xm.predict_xfg(bundle, c)
c["xpts"] = (1 - c.p_perte) * xm.predict_xpts(bundle, c, foul)
c["p_marquer"] = (1 - c.p_perte) * c.xfg
c = c[(c.role == "shooter") | ((c.role == "off") & (c.distance <= MAX_DIST))]

dec = pd.read_parquet(ROOT / "cache" / "decisions.parquet")        # mêmes tirs que le notebook 02 (sans tip-in)
c = c[c.shotId.isin(dec.index)]
c["valeur"] = np.where(c.three > 0.5, 3, 2)
pop = c.loc[c.groupby("shotId").p_marquer.idxmax()].set_index("shotId")
dan = c.loc[c.groupby("shotId").xpts.idxmax()].set_index("shotId")
print(f"{dec.shape[0]} tirs · {c.groupby('shotId').size().mean():.1f} options notées par tir (tir compris)")
""")

code(r"""
ft = data.load_table("free_throws")
ft_pts = ft[ft.shotId.notna()].groupby("shotId").outcome.sum()
S = shots.set_index("id")

r = pd.DataFrame(index=dec.index)
r["meme_option"] = pop.playerId.reindex(r.index) == dan.playerId.reindex(r.index)
r["pop_est_le_tir"] = pop.role.reindex(r.index) == "shooter"
r["dan_est_le_tir"] = dan.role.reindex(r.index) == "shooter"
r["choix"] = np.select([r.pop_est_le_tir & r.dan_est_le_tir, r.pop_est_le_tir, r.dan_est_le_tir],
                       ["les deux", "Popovich seulement", "D'Antoni seulement"], "aucun des deux")
r["pop_valeur"], r["dan_valeur"] = pop.valeur.reindex(r.index), dan.valeur.reindex(r.index)
r["gain_pts"] = dan.xpts.reindex(r.index) - pop.xpts.reindex(r.index)
r["perte_proba"] = pop.p_marquer.reindex(r.index) - dan.p_marquer.reindex(r.index)
r["points_reels"] = S.outcome.reindex(r.index) * S.value.reindex(r.index) + ft_pts.reindex(r.index).fillna(0)
r["xpts_tir_sk"] = dec.xpts_pris_sk
r["offTeamId"] = dec.offTeamId
r["equipe"] = r.offTeamId.map(team_name)

diff = r[~r.meme_option]
print(f"Popovich et D'Antoni désignent la même option sur {r.meme_option.mean():.0%} des tirs.")
print(f"Ils divergent sur {len(diff)} tirs ({1 - r.meme_option.mean():.0%}) : "
      f"choisir l'option D'Antoni rapporte alors +{diff.gain_pts.mean():.2f} pt attendu "
      f"pour {diff.perte_proba.mean():.0%} de chances de marquer en moins.")
pd.crosstab(diff.pop_valeur.map({2: "Popovich : tir à 2", 3: "Popovich : tir à 3"}),
            diff.dan_valeur.map({2: "D'Antoni : tir à 2", 3: "D'Antoni : tir à 3"}), margins=True, margins_name="total")
""")

md(r"""
**Lecture** : quand les deux écoles divergent, c'est presque toujours la même histoire : l'option la plus sûre est un tir à 2 pts, l'option la plus rentable un 3 pts (souvent via une passe).

## 3. Qu'a fait le tireur, et qu'est-ce que ça a rapporté ?
""")

code(r"""
def ci(x):
    return 1.96 * x.std() / np.sqrt(len(x)) if len(x) > 1 else np.nan

order = ["les deux", "Popovich seulement", "D'Antoni seulement", "aucun des deux"]
t = r.groupby("choix").agg(tirs=("points_reels", "size"), xpts_tir=("xpts_tir_sk", "mean"),
                           points_reels=("points_reels", "mean"), marge_95=("points_reels", ci)).reindex(order)
t["part"] = t.tirs / t.tirs.sum()
t[["tirs", "part", "xpts_tir", "points_reels", "marge_95"]]
""")

md(r"""
- **les deux** : le tir pris était à la fois le plus probable et le plus rentable (le cas idéal) ;
- **Popovich seulement** : le tireur a pris le tir le plus sûr alors qu'une option plus rentable existait ;
- **D'Antoni seulement** : il a pris le tir le plus rentable alors qu'une option plus sûre existait ;
- **aucun des deux** : une passe était à la fois plus sûre et plus rentable.

`xpts_tir` = points attendus du tir pris selon SkillCorner (shotQuality + lancers francs), `points_reels` = ce qui a vraiment été marqué, lancers francs compris. La marge à 95 % rappelle que sur 10 matchs, un écart de 0,1 à 0,2 point peut venir du hasard.

## 4. Profil des équipes : plutôt Popovich ou plutôt D'Antoni ?
Sur les tirs où les deux écoles divergent **et** où le tireur a pris l'une des deux.
""")

code(r"""
d2 = diff[diff.choix.isin(["Popovich seulement", "D'Antoni seulement"])]
prof = d2.groupby("equipe").agg(tirs=("choix", "size"),
                                 part_DAntoni=("choix", lambda s: (s == "D'Antoni seulement").mean()))
prof = prof.join(r.groupby("equipe").agg(tirs_total=("points_reels", "size"), points_reels=("points_reels", "mean")))
prof["marge_95"] = 1.96 * np.sqrt(prof.part_DAntoni * (1 - prof.part_DAntoni) / prof.tirs)
prof["profil"] = np.where(prof.part_DAntoni - prof.marge_95 > 0.5, "D'Antoni",
                          np.where(prof.part_DAntoni + prof.marge_95 < 0.5, "Popovich", "mixte / incertain"))
prof.sort_values("part_DAntoni", ascending=False)
""")

code(r"""
fig, ax = plt.subplots(figsize=(10, 0.42 * len(prof) + 1.6))
pr = prof.sort_values("part_DAntoni")
y = np.arange(len(pr))
ax.errorbar(pr.part_DAntoni, y, xerr=pr.marge_95, fmt="o", color=INK, ecolor=GRAY, capsize=3)
ax.axvline(0.5, color=GRAY, ls=":")
ax.set_yticks(y, [f"{e}  ({n} tirs)" for e, n in zip(pr.index, pr.tirs)])
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_xlabel("part des choix « D'Antoni »   (← plutôt Popovich · plutôt D'Antoni →)")
ax.set_title("Quand les deux écoles divergent, qui choisit quoi ?" + chr(10) + "10 matchs suivis · barres = marge à 95 %", loc="left",
             color=INK, fontweight="bold", fontsize=11)
fig.tight_layout()
save_fig(fig, FIG / "17_profil_popovich_dantoni.png", dpi=160)
""")

md(r"""
## 5. À retenir

1. **Saison (327 matchs)** : le mi-distance rentre plus souvent que les 3 pts (41 % contre 35-38 %) mais c'est le tir le moins rentable (0,81 pt contre 1,05-1,13). Popovich et D'Antoni ne classent les zones de la même façon qu'au cercle.
2. **Les équipes ACB ont déjà adopté le mix D'Antoni** : leurs écarts de points par tir viennent de la réussite, pas du choix des zones.
3. **Possession par possession** (10 matchs), les deux écoles désignent la même option sur 61 % des tirs. Quand elles divergent (39 %), c'est presque toujours **un 2 pts sûr contre un 3 pts rentable** (491 cas sur 547) : choisir l'option D'Antoni vaut alors +0,15 pt pour 7 % de chances de marquer en moins.
4. **Ce qu'ont fait les tireurs** : un tir à la fois le plus sûr et le plus rentable a rapporté 1,41 pt (32 % des tirs) ; « Popovich seulement » 1,07 et « D'Antoni seulement » 1,03, un écart dans la marge du hasard ; quand une passe était à la fois plus sûre et plus rentable (43 % des tirs), le tir n'a rapporté que 0,88 pt.
5. **Profils d'équipe** : de Tenerife (36 % de choix D'Antoni) à Baskonia (86 %), mais avec 14 à 35 tirs par équipe les marges se chevauchent presque toutes : **pas de conclusion d'équipe fiable** sur 10 matchs (2 équipes sur 17 sortent de la marge, ce qu'on attend du seul hasard avec 17 comparaisons).

**Le message pour la vidéo** : la vraie question n'est pas « Popovich ou D'Antoni ? » mais « le tir pris était-il la meilleure option à cet instant ? ». Le meilleur tir est souvent les deux à la fois, et le plus grand gaspillage vient des tirs pris alors qu'une passe valait mieux sur les deux critères.

**Limites** : 10 matchs seulement pour les sections 2 à 4 ; notre modèle portable compresse les extrêmes ; la meilleure des 4 passes est un maximum, donc un peu optimiste (biais du maximum), ce qui peut gonfler la catégorie « aucun des deux » ; l'ajustement selon le tireur (notebook 01, 5 bis) distingue mieux les receveurs et accentue un peu ce biais.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                "language_info": {"name": "python"}})
nbf.write(nb, OUT)
print("written", OUT)
