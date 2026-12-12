import nbformat as nbf
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "02_good_shot_vs_best_shot.ipynb"
cells = []
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from units import metres  # noqa: E402  (pieds -> pieds + mètres dans le texte)
md = lambda s: cells.append(nbf.v4.new_markdown_cell(metres(s.strip())))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 02 — Good shot vs best shot : le tir pris était-il la meilleure option ?

**Idée A.** À l'instant du lâcher, on note :
- le **tir pris** par le tireur, avec la meilleure estimation possible d'un tir réel : le `shotQuality` de SkillCorner, **ajusté selon le tireur** (notebook 01, 5 bis) et lancers francs compris ;
- une **passe puis tir** vers chacun des 4 coéquipiers, avec notre modèle portable (notebook 01) : ce sont des tirs hypothétiques, que seul un modèle « portable » peut noter.

**Une seule valeur par tir pris**, partout : verdict, outil coach, application et replay. (Avec notre modèle pour le tir pris aussi, on signalerait 26 % de tirs au lieu de 32 % ; mais les tirs signalés par la version SkillCorner sont ceux qui ont réellement le moins marqué : 0,61 pt contre 0,71.)

Pour un coéquipier, l'option est évaluée **au moment où il aurait tiré**, pas à l'instant t : pendant le vol du ballon puis le temps de réception et de tir, la défense se replace : chaque défenseur garde son élan, puis le premier qui peut arriver ferme sur le receveur (**modèle cinématique validé au notebook 04** sur 555 vraies passes). Toutes les vitesses sont **calibrées sur les données**.

**Valeur d'une option** = points attendus **lancers francs compris** (un drive au cercle provoque des fautes, un tir à 3 pts presque jamais — notebook 01, section 4 bis).

**Métrique par tir :** `écart = xPts(tir pris) − xPts(meilleure option de passe)`
- écart > 0 : le tireur a pris la meilleure option ;
- écart < 0 : un coéquipier offrait mieux.
""")

code(r"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from shotvalue import court as C, data, features, model as xm, options, sequences as sq, tracking, turnovers as TO

pd.set_option("display.precision", 3)
M = 0.3048          # 1 ft = 0,3048 m : graphiques et tableaux affichés en mètres (calculs en pieds)
INK, MUTED, BLUE, RED, GRAY = "#2b2a28", "#6b6a66", "#256abf", "#b3261e", "#b4b2ac"
plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": GRAY,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
DIV = LinearSegmentedColormap.from_list("div", ["#b3261e", "#e66767", "#f0efec", "#5598e7", "#104281"])
""")

md("## 1. Données et modèle du notebook 01")

code(r"""
shots = data.load_shots()
frames = tracking.frames_for_shots(shots)                     # cache du notebook 01
signs = tracking.orientation_signs(shots, frames)
pos = features.release_positions(shots, frames, signs)
skill = data.season_zone_skill()
rosters = data.load_rosters()
names = rosters.drop_duplicates("playerId").set_index("playerId")
names["playerId"] = names.index

bundle = xm.load(Path.cwd().parent / "models" / "xfg_portable.joblib")
foul = xm.load(Path.cwd().parent / "models" / "foul.joblib")      # lancers francs (notebook 01, section 4 bis)
print("modèle :", bundle["name"], "·", bundle["features"])
""")

md(r"""
## 2. Calibrations tirées des données

| paramètre | source |
|---|---|
| vitesse d'une passe | `passes` complètes : distance / durée de vol |
| temps réception → tir | `shots` catch-and-shoot : `releaseTime` médian |
| replacement de la défense | modèle cinématique : réaction, vitesse max, distance plancher — calibrés au notebook 04 (`arrival.PARAMS`) |
""")

code(r"""
p = data.load_table("passes")
p = p[(p.complete == True) & (p.endFrame > p.startFrame) & (p.distance > 8)]
PASS_SPEED = float((p.distance / ((p.endFrame - p.startFrame) / tracking.FPS)).median())
CATCH_TIME = float(shots[shots.catchAndShoot == True].releaseTime.median())
from shotvalue import arrival
DEFENSE = dict(arrival.PARAMS)          # ← essaie {"vmax": 13} : une défense plus rapide
RISK = joblib.load(Path.cwd().parent / "models" / "turnover.joblib")   # risque de perte (notebook 08)
MAX_DIST = 28.5    # ft : au-delà, aucun tir d'entraînement -> on ne note pas l'option
print(f"passe {PASS_SPEED:.0f} ft/s ({PASS_SPEED * M:.1f} m/s) · réception→tir {CATCH_TIME:.2f} s · défense {DEFENSE}")
""")

md("## 3. Valeur de chaque option")

code(r"""
cands = options.candidate_features(pos, skill, shots[["id", "shotClock"]].rename(columns={"id": "shotId"}))
cands = TO.add_risk(cands, pos, RISK["model"])                 # risque d'interception de chaque passe
cands = options.apply_kinematic(cands, pos, skill, PASS_SPEED, CATCH_TIME, DEFENSE)
cands["xfg"] = xm.predict_xfg(bundle, cands)
cands["xpts_brut"] = xm.predict_xpts(bundle, cands, foul)      # panier + lancers francs provoqués
cands["xpts"] = (1 - cands.p_perte) * cands.xpts_brut           # une passe perdue = 0 point
cands["option_valide"] = (cands.role == "shooter") | (cands.distance <= MAX_DIST)

taken = cands[cands.role == "shooter"].set_index("shotId")
mates = cands[(cands.role == "off") & cands.option_valide]
best = mates.loc[mates.groupby("shotId").xpts.idxmax()].set_index("shotId")

S = shots.set_index("id")
res = pd.DataFrame({
    "xpts_pris_modele": taken.xpts, "meilleure_option": best.xpts, "option_joueur": best.playerId,
    "option_zone": best.zone, "options_ouvertes": mates.groupby("shotId").size(),
}).join(S[["gameId", "shooterId", "offTeamId", "complexShotType", "catchAndShoot", "shotClock",
           "three", "outcome", "value", "zone", "period", "startGameClock"]])
res["options_ouvertes"] = res.options_ouvertes.fillna(0)
# horloge des 24 s au lâcher du ballon, lue 0, 5 et 10 images avant : elle est parfois remise à 24 s pile au
# moment du tir (ballon qui quitte la main ou touche le cercle), ce qui faisait croire à un tir « trop tôt »
res["shotClock"] = tracking.release_shot_clock(shots, frames).reindex(res.index)
# tir réellement pris : shotQuality de SkillCorner + qui tire + lancers francs (une seule valeur partout)
tkr = taken.reindex(res.index)
sk_xfg = xm.skillcorner_xfg(bundle, S.shotQuality.reindex(res.index), tkr, fallback=tkr.xfg)
res["xpts_pris"] = xm.xpts_from_xfg(sk_xfg, tkr, foul)
res["ecart"] = res.xpts_pris - res.meilleure_option
res = res.join(pos[pos.lag == 0].groupby("shotId").isDetected.sum().rename("n_detected"))
res = res[(res.complexShotType != "tip") & (S.distance.reindex(res.index) < 35)]   # pas de choix sur un tip-in
print(f"{len(res)} tirs analysés · options de passe ouvertes par tir : {res.options_ouvertes.mean():.1f} sur 4")
res[["xpts_pris", "meilleure_option", "ecart"]].describe()
""")

md(r"""
## 4. Combien de tirs avaient mieux à côté ?
On compte un tir comme « meilleure option ignorée » quand un coéquipier offrait **au moins 0,2 point de plus** par tir (≈ 10 points de réussite à 2 pts).
""")

code(r"""
SEUIL = 0.2
res["mieux_a_cote"] = res.ecart < -SEUIL
fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(res.ecart.dropna(), bins=np.arange(-1.2, 1.4, 0.05), color=BLUE, edgecolor="#fcfcfb", linewidth=1)
ax.axvline(0, color=INK, lw=1)
ax.axvline(-SEUIL, color=RED, lw=1.5, ls="--")
ax.set(xlabel="écart = xPts du tir pris − xPts de la meilleure passe", ylabel="tirs",
       title=f"{res.mieux_a_cote.mean():.0%} des tirs avaient une option nettement meilleure (écart < −{SEUIL})")

by = lambda col: res.groupby(col, observed=True).agg(tirs=("ecart", "size"), ecart_moyen=("ecart", "mean"),
                                      mieux_a_cote=("mieux_a_cote", "mean"), xpts_pris=("xpts_pris", "mean"))
res["horloge"] = pd.cut(res.shotClock, [-1, 4, 8, 14, 24], labels=["0-4 s", "4-8 s", "8-14 s", "14-24 s"])
display(by("complexShotType").sort_values("tirs", ascending=False))
display(by("horloge"))
""")

md(r"""
## 4 bis. La troisième option : garder le ballon

Un joueur n'a pas que deux choix (tirer ou passer) : il peut aussi **garder le ballon et relancer l'attaque**. Cette option vaut beaucoup avec 18 s sur l'horloge des tirs, presque rien à 2 s — c'est l'idée de Goldman & Rao (2011) : le seuil d'un « bon tir » baisse au fil de l'horloge.

**Comment on la mesure** : chaque fois qu'un joueur a eu le ballon en attaque placée **sans tirer**, on regarde ce qu'a rapporté la suite de l'action (points attendus SkillCorner des tirs suivants + lancers francs ; perte de balle = 0). On en tire une courbe *valeur de la suite selon le temps restant* (le plus petit de l'horloge des tirs et de l'horloge du match), contrainte à ne jamais baisser quand il reste plus de temps.

**Pourquoi SkillCorner ici, et pas notre modèle ?** Pour un tir **réellement pris**, le `shotQuality` de SkillCorner existe et il est meilleur (notebook 01). Notre modèle « élève », plus lisse, écrase les extrêmes (écart-type 0,26 contre 0,34) et voit mal les très mauvais tirs. Le tir pris a donc la même valeur qu'en section 3 (SkillCorner + tireur + lancers francs), et la suite de l'action est aussi mesurée avec SkillCorner. Les **passes**, elles, restent évaluées avec notre modèle : ce sont des tirs hypothétiques.

Un tir est **« trop tôt »** s'il vaut au moins 0,2 pt de moins que de continuer l'attaque.
""")

code(r"""
sk_out = sq.chance_outcomes(shots)                                  # valeur des actions, version SkillCorner
cont, keep = options.continuation_curve(sk_out.points_attendus)

res["xpts_pris_sk"] = res.xpts_pris          # même valeur que dans la section 3 (nom gardé pour les notebooks 09-11)
# horloge inconnue (7 tirs) : pas de valeur « garder » ni de verdict « trop tôt », plutôt que supposer 24 s
res["temps_restant"] = np.fmin(res.shotClock, res.startGameClock).where(res.shotClock.notna()).clip(0, 24)
res["garder"] = np.where(res.temps_restant.notna(), cont.predict(res.temps_restant.fillna(24)), np.nan)
res["trop_tot"] = res.xpts_pris_sk < res.garder - SEUIL

grid_t = np.linspace(0, 24, 97)
b = keep.groupby(pd.cut(keep.temps_restant, np.arange(0, 25, 2)), observed=True).agg(t=("temps_restant", "median"),
                                                                                     v=("valeur_suite", "mean"))
s2 = res.groupby(pd.cut(res.temps_restant, np.arange(0, 25, 2)), observed=True).agg(t=("temps_restant", "median"),
                                                                                    v=("xpts_pris_sk", "mean"))
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(grid_t, cont.predict(grid_t), color=BLUE, lw=2.5, label="garder le ballon (courbe ajustée)")
ax.scatter(b.t, b.v, color=BLUE, s=40, zorder=3, label="garder le ballon (moyennes par tranche de 2 s)")
ax.plot(s2.t, s2.v, color=RED, lw=2, marker="o", ms=7, label="tir pris (moyenne par tranche)")
ax.set(xlabel="temps restant (s) — horloge des tirs, ou du match si plus courte", ylabel="points attendus",
       title="Ce que vaut garder le ballon, selon le temps restant", xlim=(0, 24))
ax.legend(frameon=False)
fig.tight_layout()
print(f"{len(keep)} prises de balle sans tir · garder vaut {cont.predict([20])[0]:.2f} pt à 20 s, "
      f"{cont.predict([8])[0]:.2f} à 8 s, {cont.predict([2])[0]:.2f} à 2 s")
""")

code(r"""
print(f"Tirs avec une passe nettement meilleure : {res.mieux_a_cote.mean():.0%} · "
      f"tirs « trop tôt » (garder nettement meilleur) : {res.trop_tot.mean():.0%} · "
      f"l'un ou l'autre : {(res.mieux_a_cote | res.trop_tot).mean():.0%}")
t1 = res.groupby("horloge", observed=True).agg(tirs=("trop_tot", "size"), trop_tot=("trop_tot", "mean"),
                                               passe_meilleure=("mieux_a_cote", "mean"),
                                               garder_vaut=("garder", "mean"), tir_vaut=("xpts_pris_sk", "mean"))
display(t1)
display(res.groupby("complexShotType").agg(tirs=("trop_tot", "size"), trop_tot=("trop_tot", "mean"),
                                           passe_meilleure=("mieux_a_cote", "mean"))
        .sort_values("tirs", ascending=False).head(8))
""")

md(r"""
**Lecture** : un tir « trop tôt » valait nettement moins que de simplement continuer l'attaque. Plus il reste de temps, plus garder le ballon vaut cher, donc plus un tir moyen peut être « trop tôt » ; en fin d'horloge, continuer ne vaut presque plus rien et les tirs difficiles redeviennent des choix raisonnables — la mesure ne les pénalise plus.
""")

code(r"""
# résultats tir par tir, réutilisés par le notebook 09 (replays en direct)
res.drop(columns=["sequence"], errors="ignore").to_parquet(Path.cwd().parent / "cache" / "decisions.parquet")
""")

md(r"""
## 5. Un exemple concret
Le tir où l'écart est le plus grand, parmi ceux où les 10 joueurs sont réellement vus par la caméra. Cercles = attaquants, colorés par la valeur de leur option ; croix grises = défenseurs ; pointillés = lignes de passe (rouge si le risque de perte dépasse 5 % ou si le joueur est trop loin du panier).
""")

code(r"""
def plot_option_snapshot(shot_id, ax):
    c = cands[cands.shotId == shot_id].copy()
    c.loc[c.role == "shooter", "xpts"] = res.xpts_pris.get(shot_id, np.nan)      # valeur officielle du tir pris
    d = pos[(pos.shotId == shot_id) & (pos.lag == 0) & (pos.role == "def")]
    C.draw_fiba(ax)
    norm = TwoSlopeNorm(vcenter=1.08, vmin=0.4, vmax=1.6)
    sh = c[c.role == "shooter"].iloc[0]
    for _, r in c[c.role == "off"].iterrows():
        ax.plot([sh.y, r.y], [sh.x, r.x], ls=":", lw=1.5, color=RED if r.p_perte >= 0.05 or not r.option_valide else GRAY, zorder=2)
    ax.scatter(d.y, d.x, marker="x", s=90, color=MUTED, lw=2, zorder=3)
    sc = ax.scatter(c.y, c.x, c=c.xpts, cmap=DIV, norm=norm, s=[420 if r == "shooter" else 260 for r in c.role],
                    edgecolor=INK, linewidth=[2.5 if r == "shooter" else 1 for r in c.role], zorder=4)
    for _, r in c.iterrows():
        nm = names.name.get(r.playerId, "?").split()[-1]
        tag = "TIREUR · " if r.role == "shooter" else ""
        ax.annotate(f"{tag}{nm}\n{r.xpts:.2f}", (r.y, r.x), xytext=(0, 16), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK)
    return sc

ex = res[(res.n_detected == 10)].sort_values("ecart").index[0]
r = res.loc[ex]
fig, ax = plt.subplots(figsize=(7, 7))
sc = plot_option_snapshot(ex, ax)
fig.colorbar(sc, ax=ax, fraction=0.04, label="points attendus de l'option")
ax.set_title(f"{names.name.get(r.shooterId)} tire ({r.complexShotType}, {r.xpts_pris:.2f} xPts)\n"
             f"alors que {names.name.get(r.option_joueur)} valait {r.meilleure_option:.2f} xPts "
             f"· match {r.gameId}, P{r.period}, {r.startGameClock // 60:.0f}:{r.startGameClock % 60:02.0f}",
             fontsize=10.5, color=INK, loc="left")
""")

md(r"""
## 6. Qui choisit bien ses tirs ?
Par tireur (au moins 15 tirs sur les 10 matchs) : la qualité moyenne des tirs pris (axe x) et l'écart moyen avec la meilleure option (axe y). En haut à droite : de bons tirs **et** les bons choix. Graphique avec **skillcornerviz**, la librairie de SkillCorner.
""")

code(r"""
from skillcornerviz.standard_plots import scatter_plot

players = (res.groupby("shooterId")
           .agg(tirs=("ecart", "size"), xpts_pris=("xpts_pris", "mean"), ecart_moyen=("ecart", "mean"),
                mieux_a_cote=("mieux_a_cote", "mean"))
           .query("tirs >= 15").join(names[["name", "teamName"]]).reset_index())
players["label"] = players.name.str.split().str[-1]
top = players.nlargest(3, "ecart_moyen").shooterId.tolist()
low = players.nsmallest(3, "ecart_moyen").shooterId.tolist()
fig, ax = scatter_plot.plot_scatter(df=players, x_metric="xpts_pris", y_metric="ecart_moyen",
                                    x_label="xPts moyen des tirs pris", y_label="Écart moyen avec la meilleure passe",
                                    data_point_id="shooterId", data_point_label="label",
                                    primary_highlight_group=top, secondary_highlight_group=low,
                                    primary_highlight_color=BLUE, secondary_highlight_color=RED,
                                    plot_title=f"Sélection de tir · {len(players)} joueurs · 10 matchs ACB 2025-26")
players.sort_values("ecart_moyen", ascending=False)
""")

md("### Par équipe")

code(r"""
teams = (res.join(rosters.drop_duplicates("teamId").set_index("teamId").teamName, on="offTeamId")
         .groupby("teamName").agg(tirs=("ecart", "size"), xpts_pris=("xpts_pris", "mean"),
                                  ecart_moyen=("ecart", "mean"), mieux_a_cote=("mieux_a_cote", "mean"))
         .sort_values("ecart_moyen", ascending=False))
teams
""")

md(r"""
## 7. Robustesse : seulement les tirs où les 10 joueurs sont détectés
Un joueur hors caméra a une position extrapolée (≈ 4,5 ft d'erreur). Si les conclusions tiennent sur ce sous-échantillon, elles ne viennent pas d'un artefact de tracking.
""")

code(r"""
full = res.agg({"ecart": "mean", "mieux_a_cote": "mean", "xpts_pris": "mean", "meilleure_option": "mean"})
clean = res[res.n_detected == 10].agg({"ecart": "mean", "mieux_a_cote": "mean", "xpts_pris": "mean",
                                       "meilleure_option": "mean"})
pd.DataFrame({"tous les tirs": full, "10 joueurs détectés": clean}).T.assign(
    tirs=[len(res), int((res.n_detected == 10).sum())])
""")

md(r"""
### Sensibilité au risque de perte
Le modèle de risque (notebook 08) apprend sur les passes **réellement tentées** : pour une passe que personne n'a osé lancer à travers une défense dense, il sous-estime probablement le risque. On regarde donc ce que devient le résultat si le vrai risque est 2, 3 ou 5 fois plus élevé — et avec l'ancienne règle (passe exclue si un défenseur est à moins de 2 ft de la ligne).
""")

code(r"""
mates_all = cands[(cands.role == "off") & (cands.distance <= MAX_DIST)]
tk_all = res.xpts_pris                      # même valeur du tir pris que partout ailleurs
sens = {}
for k in (1, 2, 3, 5):
    v = (1 - np.clip(k * mates_all.p_perte, 0, 1)) * mates_all.xpts_brut
    sens[f"risque × {k}"] = ((tk_all - v.groupby(mates_all.shotId).max().reindex(res.index)) < -SEUIL).mean()
old = mates_all[mates_all.lane_min_def >= 2]
sens["ancienne règle (< 0,6 m exclue)"] = ((tk_all - old.xpts_brut.groupby(old.shotId).max().reindex(res.index)) < -SEUIL).mean()
print(f"risque des passes hypothétiques : médiane {mates_all.p_perte.median():.1%}, 10 % les plus risquées ≥ {mates_all.p_perte.quantile(.9):.1%}")
pd.Series(sens, name="tirs avec une passe nettement meilleure").to_frame()
""")

md(r"""
## 8. À toi de jouer — et limites à garder en tête

**Expériences :**
1. Change `SEUIL` (0,1 ? 0,3 ?) et regarde comment bougent les classements.
2. Rends la défense plus rapide : `DEFENSE["vmax"] = 13` (au lieu de 11) ou plus réactive : `DEFENSE["reaction"] = 0.3`. Les options de passe perdent-elles leur intérêt ?
3. Regarde d'autres exemples : remplace `.index[0]` par `.index[1]`, `[2]`… dans la section 5.
4. Filtre par type de tir (`complexShotType`) : les `dribblePullUp` sont-ils plus souvent de mauvais choix que les `catchAndShoot` ?

**Limites (v1) :**
- Option « garder le ballon / réattaquer » absente : un tir à 0,9 xPts à 2 s de la fin de l'horloge peut rester le bon choix → à ajouter avec l'horloge des tirs.
- Risque de perte de balle : modèle appris sur 73 passes perdues (notebook 08) ; la contre-attaque adverse après une perte n'est pas comptée.
- **Biais du maximum** : on compare un tir à la *meilleure* de 4 options estimées avec du bruit ; le max de valeurs bruitées est mécaniquement surestimé, donc la part de « mieux à côté » est un peu gonflée.
- Un seul défenseur ferme sur le receveur (le premier qui peut arriver) ; les doubles rotations ne sont pas modélisées.
- Le modèle de tir est imparfait (log loss 0,64 vs 0,615 pour SkillCorner) et 10 matchs restent un petit échantillon : les classements par joueur sont **indicatifs**.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                "language_info": {"name": "python"}})
nbf.write(nb, OUT)
print("written", OUT)
