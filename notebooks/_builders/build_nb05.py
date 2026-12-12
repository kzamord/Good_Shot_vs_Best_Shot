import nbformat as nbf
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "05_la_defense_jugee_sur_toutes_les_options.ipynb"
cells = []
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from units import metres  # noqa: E402  (pieds -> pieds + mètres dans le texte)
md = lambda s: cells.append(nbf.v4.new_markdown_cell(metres(s.strip())))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 05 — La défense jugée sur toutes les options (C)

**La question :** quand un défenseur quitte son joueur pour aider, est-ce que ça paie ?

Juger une aide sur le seul tireur est trompeur : un défenseur qui ferme le drive mais laisse le corner grand ouvert a *déplacé* le danger, pas supprimé. On juge donc chaque aide sur **toutes les options de l'attaque** (le tir pris et chaque passe possible, défense cinématique et lancers francs compris — notebooks 01 à 04) :

1. chaque défenseur a une **place normale** : sur la ligne entre son joueur et le panier, à la distance que les défenseurs gardent d'habitude (mesurée sur les données — l'idée suit Franks, Miller, Bornn & Goldsberry 2015) ;
2. s'il en est loin (≥ 4 ft), il est en train d'**aider** ou de **tourner** ;
3. on rejoue l'instant du tir **en le remettant à sa place**, et on recalcule la meilleure option de l'attaque :

$$\text{valeur de l'aide} = V(\text{resté à sa place}) - V(\text{réel})$$

- **positive** : son aide a retiré plus qu'elle n'a ouvert → **bonne aide** ;
- **négative** : elle a ouvert une option plus dangereuse que celle qu'elle fermait → **mauvaise aide**.

$V$ = la valeur de la meilleure option de l'attaque à cet instant (le tir pris ou la meilleure passe ouverte).
""")

code(r"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from shotvalue.io import save_fig
from shotvalue import court as C, data, defense, features, model as xm, options, tracking

pd.set_option("display.precision", 3)
M = 0.3048          # 1 ft = 0,3048 m : graphiques et tableaux affichés en mètres (calculs en pieds)
INK, MUTED, GRAY, SURF = "#2b2a28", "#6b6a66", "#b4b2ac", "#fcfcfb"
BLUE, RED = "#2a78d6", "#e34948"
DIV = LinearSegmentedColormap.from_list("div", ["#b3261e", "#e66767", "#f0efec", "#5598e7", "#104281"])
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRAY,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
FIG = Path.cwd().parent / "figures"
PASS_SPEED, CATCH_TIME, MIN_DEV = 51.3, 0.8, 4.0

shots = data.load_shots()
frames = tracking.frames_for_shots(shots)
signs = tracking.orientation_signs(shots, frames)
pos = features.release_positions(shots, frames, signs)
skill = data.season_zone_skill()
bundle = xm.load(Path.cwd().parent / "models" / "xfg_portable.joblib")
foul = xm.load(Path.cwd().parent / "models" / "foul.joblib")
rosters = data.load_rosters()
rosters["playerId"] = rosters.playerId.map(lambda q: data.canonical_ids().get(q, q))   # ids fusionnés
names = rosters.drop_duplicates("playerId").set_index("playerId")
""")

md(r"""
## 1. La place normale d'un défenseur

Mesurée au moment des tirs, avec les affectations défensives de SkillCorner (`matchups` : qui défend sur qui).
- **Sans ballon** : plus son joueur est loin du ballon, plus le défenseur se décale vers le panier (l'aide côté faible).
- **Sur le tireur** : la distance de contestation habituelle au lâcher.
""")

code(r"""
assign = defense.assignments(shots)
curve = defense.normal_spot_curve(pos, assign)
spots = defense.normal_spots(pos, assign, curve)
off = spots[spots.role == "off"]

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.scatter(off.man_ball * M, off.along * M, s=6, alpha=0.15, color=BLUE, edgecolor="none")
ax.plot(np.asarray(curve["centres"]) * M, np.asarray(curve["gaps"]) * M, color=INK, lw=2.5, marker="o", ms=8, label="place normale (médiane)")
ax.axhline(0, color=GRAY, lw=1)
ax.set(xlim=(0, 12), ylim=(-2, 6), xlabel="distance du joueur au ballon (m)",
       ylabel="décalage du défenseur vers le panier (m)",
       title=f"Où se placent les défenseurs sans ballon · sur le tireur : {curve['on_ball'] * M:.1f} m")
ax.legend(frameon=False)
print(f"défenseurs à ≥ {MIN_DEV * M:.1f} m de leur place normale : {(spots.deviation >= MIN_DEV).mean():.0%}")
""")

md("## 2. La valeur de chaque aide")

code(r"""
import joblib
from shotvalue import turnovers as TO
RISK = joblib.load(Path.cwd().parent / "models" / "turnover.joblib")["model"]   # risque de perte (notebook 08)
helps = defense.help_values(pos, shots, skill, bundle, foul, PASS_SPEED, CATCH_TIME, curve, min_deviation=MIN_DEV,
                            risk_model=RISK)
helps["type"] = np.where(helps.on_shooter, "contestation du tireur", "aide (sans ballon)")
helps["defenseur"] = helps.defPlayerId.map(names.name)
helps["equipe"] = helps.defPlayerId.map(names.teamName)
helps["gameId"] = helps.shotId.map(shots.set_index("id").gameId)
SEUIL = 0.05
(helps.groupby("type").agg(cas=("help_value", "size"), valeur_moyenne=("help_value", "mean"),
                           bonne=("help_value", lambda v: (v > SEUIL).mean()),
                           neutre=("help_value", lambda v: v.abs().le(SEUIL).mean()),
                           mauvaise=("help_value", lambda v: (v < -SEUIL).mean())))
""")

md(r"""
**Lecture.** La plupart des aides sont **neutres** : elles ne changent pas la meilleure option de l'attaque. Quand elles changent quelque chose, les aides sans ballon sont un peu plus souvent bonnes que mauvaises. Le défenseur du tireur, lui, quand il est loin de sa distance de contestation, coûte presque toujours des points : c'est le closeout en retard.
""")

md(r"""
## 3. Deux scènes : la réalité et « s'il était resté à sa place »

À gauche la scène réelle, à droite la même avec le défenseur entouré remis à sa place normale. Les attaquants sont colorés par la valeur de leur option (tir pris ou passe), en points attendus.
""")

code(r"""
from matplotlib.lines import Line2D
DEF_COLOR, HELP_COLOR = "#7b3fa0", "#f5a300"     # défenseurs : bulles violettes numérotées · défenseur qui aide : anneau orange

def scene_values(shot_id, def_id=None, spot=None):
    p = pos[pos.shotId == shot_id].copy()
    if def_id is not None:
        hit = p.playerId == def_id
        p.loc[hit, "x"], p.loc[hit, "y"] = spot
    clock = shots.loc[shots.id == shot_id, ["id", "shotClock"]].rename(columns={"id": "shotId"})
    c = options.candidate_features(p, skill, clock)
    c = TO.add_risk(c, p, RISK)
    c = options.apply_kinematic(c, p, skill, PASS_SPEED, CATCH_TIME)
    c["xpts"] = (1 - c.p_perte) * xm.predict_xpts(bundle, c, foul)
    c["valide"] = (c.role == "shooter") | (c.distance <= 28.5)
    return p[p.lag == 0], c

def draw_scene(ax, now, c, title, mover=None, home=None):
    C.draw_fiba(ax)
    norm = TwoSlopeNorm(vcenter=1.08, vmin=0.5, vmax=1.6)
    d = now[now.role == "def"]
    ax.scatter(d.y, d.x, s=260, color=DEF_COLOR, edgecolor="white", linewidth=1.3, zorder=5)
    for _, r in d.iterrows():
        j = names.jersey.get(r.playerId)
        if j is not None and j == j:
            ax.text(r.y, r.x, str(j), ha="center", va="center", fontsize=7.5, fontweight="bold", color="white", zorder=5.5)
    if mover is not None:
        m = now[now.playerId == mover]
        ax.scatter(m.y, m.x, s=700, facecolor="none", edgecolor=HELP_COLOR, lw=3.5, zorder=4)
    if home is not None:
        ax.annotate("", xy=(home[1], home[0]), xytext=(now[now.playerId == mover].y.iloc[0], now[now.playerId == mover].x.iloc[0]),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5, ls="--"), zorder=5)
    v = c[c.valide]
    sc = ax.scatter(v.y, v.x, c=v.xpts, cmap=DIV, norm=norm, s=[380 if r == "shooter" else 240 for r in v.role],
                    edgecolor=INK, linewidth=[2.5 if r == "shooter" else 1 for r in v.role], zorder=6)
    ko = c[~c.valide]
    ax.scatter(ko.y, ko.x, s=240, facecolor="none", edgecolor=GRAY, zorder=6)
    best = v.xpts.max()
    for _, r in v.iterrows():
        ax.annotate(f"{r.xpts:.2f}", (r.y, r.x), xytext=(0, 14), textcoords="offset points", ha="center",
                    fontsize=9, color=INK, fontweight="bold" if r.xpts == best else "normal")
    ax.set_title(f"{title}\nmeilleure option : {best:.2f} pt", loc="left", fontsize=10.5, color=INK)
    return sc

def compare(row, label):
    now, c0 = scene_values(row.shotId)
    _, c1 = scene_values(row.shotId, row.defPlayerId, (row.nx, row.ny))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.6), layout="constrained")
    draw_scene(axes[0], now, c0, "Réel", mover=row.defPlayerId)
    sc = draw_scene(axes[1], now.assign(x=np.where(now.playerId == row.defPlayerId, row.nx, now.x),
                                        y=np.where(now.playerId == row.defPlayerId, row.ny, now.y)),
                    c1, "S'il était resté à sa place", mover=row.defPlayerId)
    fig.colorbar(sc, ax=axes, fraction=0.03, label="points attendus de l'option (attaquants)")
    fig.legend(handles=[
        Line2D([], [], ls="", marker="o", ms=12, color=DEF_COLOR, markeredgecolor="white", label="défenseur (numéro de maillot)"),
        Line2D([], [], ls="", marker="o", ms=13, markerfacecolor="none", markeredgecolor=HELP_COLOR, markeredgewidth=3,
               label="défenseur qui aide (déplacé à droite)"),
        Line2D([], [], ls="", marker="o", ms=11, color="#5598e7", markeredgecolor=INK,
               label="attaquant : couleur = valeur de son option (rouge faible → bleu forte)"),
        Line2D([], [], ls="", marker="o", ms=11, markerfacecolor="none", markeredgecolor=GRAY,
               label="attaquant hors de portée de tir")],
        loc="outside lower center", ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle(f"{label} — {row.defenseur} ({row.equipe}) · valeur de l'aide {row.help_value:+.2f} pt",
                 x=0.01, ha="left", color=INK, fontsize=12)
    return fig

clean = helps[(helps.type == "aide (sans ballon)")].merge(
    pos[(pos.lag == 0) & (pos.playerId != -1)].groupby("shotId").isDetected.sum().rename("vus"), on="shotId")
clean = clean[clean.vus == 10]
good = clean.sort_values("help_value", ascending=False).iloc[0]
bad = clean.sort_values("help_value").iloc[0]
save_fig(compare(good, "Bonne aide"), FIG / "08_bonne_aide.png", dpi=150, bbox_inches="tight")
save_fig(compare(bad, "Mauvaise aide"), FIG / "09_mauvaise_aide.png", dpi=150, bbox_inches="tight")
""")

md(r"""
## 4. Qui aide bien ?

Somme des valeurs d'aide par défenseur (aides sans ballon, au moins `MIN_AIDES` aides sur les 10 matchs). Une somme = des points d'options retirés à l'attaque (positive) ou offerts (négative).

⚠️ **Prudence** : 10 matchs, 25 à 40 aides par joueur. Le test de stabilité ci-dessous dit dans quelle mesure ce classement est déjà fiable.
""")

code(r"""
MIN_AIDES = 25
aides = helps[helps.type == "aide (sans ballon)"]
players = (aides.groupby("defPlayerId")
           .agg(aides=("help_value", "size"), total=("help_value", "sum"), moyenne=("help_value", "mean"),
                bonnes=("help_value", lambda v: (v > SEUIL).sum()), mauvaises=("help_value", lambda v: (v < -SEUIL).sum()))
           .query("aides >= @MIN_AIDES"))
players["defenseur"] = players.index.map(names.name)
players["equipe"] = players.index.map(names.teamName)
players = players.sort_values("total")

fig, ax = plt.subplots(figsize=(9, 0.3 * len(players) + 1.2))
ax.barh(range(len(players)), players.total, color=[BLUE if v > 0 else RED for v in players.total], height=0.7)
ax.axvline(0, color=INK, lw=1)
ax.set_yticks(range(len(players)), [f"{n} ({e})" for n, e in zip(players.defenseur, players.equipe)], fontsize=8)
ax.set(xlabel="points d'options retirés à l'attaque (somme sur les aides)", title=f"Valeur des aides défensives — joueurs avec ≥ {MIN_AIDES} aides")
fig.tight_layout()
save_fig(fig, FIG / "10_valeur_des_aides.png", dpi=150, bbox_inches="tight")
players.sort_values("total", ascending=False)
""")

code(r"""
# stabilité : chaque équipe ne joue qu'1 ou 2 des 10 matchs, donc on coupe les aides de chaque joueur
# en deux (une sur deux, dans l'ordre du temps) : la moyenne d'une moitié prédit-elle celle de l'autre ?
half = aides.sort_values("shotId").assign(moitie=lambda t: np.where(t.groupby("defPlayerId").cumcount() % 2 == 0, "A", "B"))
split = half.groupby(["defPlayerId", "moitie"]).help_value.agg(["mean", "size"]).unstack()
split = split[(split["size"]["A"] >= 10) & (split["size"]["B"] >= 10)]
r = np.corrcoef(split["mean"]["A"], split["mean"]["B"])[0, 1]
print(f"{len(split)} joueurs avec ≥ 10 aides dans chaque moitié · corrélation moitié A / moitié B : {r:.2f}")
print("(proche de 0 = classement encore dominé par le bruit ; proche de 1 = déjà fiable)")
""")

md("## 5. Par équipe")

code(r"""
(helps.groupby(["equipe", "type"]).help_value.agg(["size", "mean", "sum"]).unstack("type")
      .sort_values(("sum", "aide (sans ballon)"), ascending=False))
""")

md(r"""
## 6. Limites et suite

- **La place normale est une moyenne** : un défenseur loin de sa place peut suivre une consigne (prise à deux, zone…). La mesure dit ce que l'aide a *coûté ou rapporté*, pas si elle respectait le plan de jeu.
- **Un seul défenseur bouge à la fois** dans le scénario « resté à sa place » : les rotations en chaîne (A aide, B compense) sont jugées défenseur par défenseur.
- **Un instant, celui du tir.** Étendre aux passes et aux drives multipliera les situations (et la fiabilité des classements).
- **10 matchs** : les classements de joueurs sont indicatifs (voir le test de stabilité).

**Suite (tâche 1 b)** : les **couvertures de pick** (`over`, `under`, `switch`, `show`, `soft`…) — laquelle laisse les meilleures options à l'attaque ?
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                "language_info": {"name": "python"}})
nbf.write(nb, OUT)
print("written", OUT)
