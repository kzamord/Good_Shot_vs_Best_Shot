import nbformat as nbf
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "03_exploration_des_tirs.ipynb"
cells = []
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from units import metres  # noqa: E402  (pieds -> pieds + mètres dans le texte)
md = lambda s: cells.append(nbf.v4.new_markdown_cell(metres(s.strip())))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 03 — Exploration des tirs : zones, distances, types, build-ups, replay

1. **L'échiquier** : le terrain découpé en cases de 5 × 5 ft — tirs tentés, réussis, % de réussite, points par tir
2. **La distance de tir** : où se tire-t-on, et ce que ça rapporte
3. **Le type de tir** selon la distance et la zone
4. **Les actions avant le tir** : patterns de build-up et ce qu'ils rapportent
5. **Le replay** : une action recréée à partir du tracking (GIF)

Données : les 1 459 tirs des 10 matchs trackés (événements + tracking).
""")

md(r"""
## Lexique

**Préfixes des agrégats saison**

| préfixe | signifie | exemple |
|---|---|---|
| `cns_` | **c**atch **n**' **s**hoot : tir dans la foulée d'une réception (≤ 1,5 s, sans dribble significatif) | `cns_three_mades` |
| `od_` | **o**ff the **d**ribble : tir après dribble(s) | `od_attempts` |
| `cl_` | **c**ontest **l**evel : niveau de contestation (`open` < `light` < `average` < `plus` < `blocked`) | `cl_open_fg_percentage` |
| `cst_` | **c**omplex **s**hot **t**ype : type de tir détaillé (layup, floater, stepback…) | `cst_floater_attempts` |
| `zone_` | zone du terrain (restricted area, paint, mid-range, corner 3…) | `zone_corner_3_attempts` |
| `contested_` / `uncontested_` | version à 2 catégories de `cl_` | |

**Les 3 types d'écran** (nombre sur les 10 matchs)

| table | ce que c'est | variantes dans les données |
|---|---|---|
| `picks` — **écran porteur** (1 520) | un coéquipier (le *screener*, souvent l'intérieur) se plante contre le défenseur **du porteur du ballon**. *Pick-and-roll* : le screener plonge vers le panier ; *pick-and-pop* : il s'écarte pour tirer | `locationType` : `middle` (axe, haut de la raquette), `wing` (aile), `stepUp` (l'intérieur **monte** chercher le porteur, souvent tôt dans l'action) |
| `handoffs` — **hand-off / DHO** (417) | le porteur (*setter*) **remet le ballon de la main à la main** à un coéquipier qui passe au ras (*receiver*) et fait écran sur son défenseur au passage — un pick « en mouvement » | mêmes `locationType` que les picks |
| `off_ball_screens` — **écran sans ballon** (1 103) | écran posé **loin du ballon** pour libérer un joueur qui coupe (*cutter*) : il sort vers l'aile / le corner pour tirer ou plonge vers le panier (down screen, pin-down, flare, back screen… : SkillCorner ne distingue pas ces sous-types) | — |

**Comment la défense répond** (les docs SkillCorner listent ces valeurs sans les définir : ci-dessous, le sens habituel en basket)

| colonne | valeur | signification |
|---|---|---|
| sur le porteur (`bhrDefType`, `receiverDefType`) | `over` | le défenseur passe **devant** l'écran (côté ballon) et colle au porteur |
| | `under` | il passe **derrière** l'écran : laisse un tir, ferme la pénétration |
| | `switch` | les deux défenseurs **échangent** leur joueur |
| | `ice` | on **pousse le porteur vers la ligne de fond** pour l'empêcher d'utiliser l'écran |
| | `blitz` | **prise à deux** du porteur |
| sur le screener (`scrDefType`, `setterDefType`) | `soft` | le défenseur de l'intérieur **recule** vers le panier (le *drop*) |
| | `show` | il **sort brièvement** devant le porteur pour le ralentir, puis revient |
| sur le cutter (`cutterDefType`) | `trail` | le défenseur **suit** le cutter dans son dos, à travers l'écran |
| | `whip` | il **contourne** l'écran par l'autre côté pour arriver avant lui |
| | `top lock` / `ride` | il se place **au-dessus** pour lui refuser la sortie / il l'accompagne collé |
| sur le screener d'un écran sans ballon (`screenerDefType`) | `drop` | **reste en retrait** |
| | `jam` | **gêne** le cutter à la sortie de l'écran |
| | `show` / `switch` | sort brièvement / échange |

**Les autres actions**

| table | ce que c'est |
|---|---|
| `drives` | **pénétration** en dribble vers le panier. `category` = d'où il vient (pick, handoff, iso, closeout…), `endType` = comment il finit (tir près du cercle, passe vers l'extérieur *kickout*, passe intérieure, pull-up, perte…), `blowby` = le porteur a battu son défenseur |
| `isolations` | **1 contre 1 sans écran** |
| `posts` | **poste bas** : jeu dos au panier près de la raquette (`section` gauche / milieu / droite, `dribbledInto` = arrivé en dribble plutôt que sur réception) |
| `closeouts` | action **défensive** : un défenseur court sur un joueur qui vient de recevoir le ballon |
| `chances` / `possessions` | une possession = le temps où l'équipe a le ballon ; une chance = une tentative de marquer (un rebond offensif ouvre une nouvelle chance dans la même possession) |

Le champ `direct` (picks, handoffs, écrans…) vaut vrai quand l'action débouche **directement** sur un tir, une passe décisive ou une faute.
""")


code(r"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from shotvalue.io import save_fig
from shotvalue import animate, court as C, data, sequences, tracking

pd.set_option("display.precision", 2)
M = 0.3048          # 1 ft = 0,3048 m : graphiques et tableaux affichés en mètres (calculs en pieds)
pd.set_option("display.max_columns", None)
INK, MUTED, GRAY, SURF = "#2b2a28", "#6b6a66", "#b4b2ac", "#fcfcfb"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7"]   # ordre fixe
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#b7d3f6", "#6da7ec", "#256abf", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#b3261e", "#e66767", "#f0efec", "#5598e7", "#104281"])
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRAY,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
FIG = Path.cwd().parent / "figures"

shots = data.load_shots()
shots = shots[~shots.fouled_miss].copy()          # les tirs manqués sur faute sont des lancers francs
shots["pts"] = shots.outcome * shots.value
shots["xpts"] = shots.shotQuality / 100 * shots.value   # points attendus selon SkillCorner
print(f"{len(shots)} tirs · {shots.outcome.mean():.1%} de réussite · {shots.pts.mean():.2f} pt/tir")
""")

md(r"""
## 1. L'échiquier

Le demi-terrain est découpé en cases de **5 × 5 ft** (≈ 1,5 m) et nommé **comme un échiquier**, vu depuis le milieu de terrain en regardant le panier :
- colonnes **A → J** de gauche à droite ;
- rangées **1 → 7** depuis la ligne de fond (la rangée 1 longe la ligne de fond).

Le panier est sur la frontière **E2 / F2** ; les corners à 3 pts sont en **A1-A2** et **J1-J2** ; la ligne des lancers francs passe en rangée 4. On peut ainsi dire « il tire depuis H6 » ou « la défense lui laisse G3 ». Chaque tir reçoit sa case (colonne `case`).

Attention : une case à cheval sur la ligne à 3 pts mélange des tirs à 2 et à 3 — c'est pour ça que les **points par tir** comparent mieux les cases que le % de réussite. Les cases avec moins de `MIN_TIRS` tirs sont laissées vides dans les panneaux de %.
""")

code(r"""
from matplotlib.patches import Rectangle

shots["case"] = C.chess_square(shots.x, shots.y)
MIN_TIRS = 8
ye, xe = C.Y_EDGES, C.X_EDGES
yc, xc = (ye[:-1] + ye[1:]) / 2, (xe[:-1] + xe[1:]) / 2
names_grid = [[C.chess_square(x, y) for x in xc] for y in yc]

def coords(ax):
    for y, f in zip(yc, C.FILES):
        ax.text(y, xe[0] - 2.2, f, ha="center", va="top", fontsize=10, color=INK, fontweight="bold")
    for x, r in zip(xc, range(1, len(xc) + 1)):
        ax.text(ye[0] - 1.2, x, str(r), ha="right", va="center", fontsize=10, color=INK, fontweight="bold")
    ax.set_xlim(ye[0] - 3.5, ye[-1] + 1)
    ax.set_ylim(xe[0] - 5, xe[-1] + 1)

# le plateau : cases claires / foncées comme aux échecs, avec leur nom
fig, ax = plt.subplots(figsize=(7.5, 6))
for a, y0 in enumerate(ye[:-1]):
    for b, x0 in enumerate(xe[:-1]):
        ax.add_patch(Rectangle((y0, x0), C.SQUARE, C.SQUARE, color="#e9e4d8" if (a + b) % 2 else "#c9bfa8", zorder=0))
        ax.text(y0 + 0.4, x0 + 0.4, names_grid[a][b], fontsize=7.5, color=INK, ha="left", va="bottom", zorder=6)
C.draw_fiba(ax, line_color=INK)
coords(ax)
ax.set_title("Le plateau : chaque case a un nom (panier en bas)", loc="left", fontsize=12, color=INK)
save_fig(fig, FIG / "05a_plateau.png", dpi=150, bbox_inches="tight")
""")

code(r"""
# lancers francs provoqués (pour le panneau « lancers francs compris »)
att = data.load_shots()
att = att[att.distance < 35].copy()
ft = data.load_table("free_throws")
att["pts_lf"] = att.outcome * att.value + att.id.map(ft[ft.shotId.notna()].groupby("shotId").outcome.sum()).fillna(0)

h2 = lambda df, w=None: np.histogram2d(df.y, df.x, bins=[ye, xe], weights=w)[0]
tent, reus, pts = h2(shots), h2(shots, shots.outcome.astype(float)), h2(shots, shots.pts)
tent_lf, pts_lf = h2(att), h2(att, att.pts_lf)
with np.errstate(invalid="ignore", divide="ignore"):
    pct = np.where(tent >= MIN_TIRS, reus / tent, np.nan)
    pps = np.where(tent >= MIN_TIRS, pts / tent, np.nan)
    ppa = np.where(tent_lf >= MIN_TIRS, pts_lf / tent_lf, np.nan)

panels = [(tent, "Tirs tentés", SEQ, None, "{:.0f}"), (reus, "Tirs réussis", SEQ, None, "{:.0f}"),
          (pct, "% de réussite", SEQ, None, "{:.0%}"),
          (pps, "Points par tir (paniers)", DIV, TwoSlopeNorm(1.08, 0.3, 1.86), "{:.2f}"),
          (ppa, "Points par tentative, lancers francs compris", DIV, TwoSlopeNorm(1.08, 0.3, 1.86), "{:.2f}")]
fig, axes = plt.subplots(1, 5, figsize=(28, 6), layout="constrained")
for ax, (H, title, cmap, norm, fmt) in zip(axes, panels):
    C.draw_fiba(ax)
    ax.pcolormesh(ye, xe, H.T, cmap=cmap, norm=norm, alpha=0.85, zorder=0, edgecolors=SURF, linewidth=1)
    for a, y in enumerate(yc):
        for b, x in enumerate(xc):
            if tent[a, b] > 0 and not np.isnan(H[a, b]):
                ax.text(y, x, fmt.format(H[a, b]), ha="center", va="center", fontsize=7.5, color=INK, zorder=5)
    coords(ax)
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="semibold")
fig.suptitle("L'échiquier des tirs — cases de 1,5 m (colonnes A-J, rangées 1-7) · 10 matchs ACB 2025-26 · panier en bas",
             x=0.01, ha="left", color=INK, fontsize=13)
save_fig(fig, FIG / "05_echiquier.png", dpi=150, bbox_inches="tight")
""")

code(r"""
# le tableau des cases : où l'on tire le plus, ce que ça rapporte, et le tir typique de la case
att["case"] = C.chess_square(att.x, att.y)
par_case = (shots.groupby("case").agg(tirs=("id", "size"), reussite=("outcome", "mean"), pts_par_tir=("pts", "mean"),
                                      tir_typique=("complexShotType", lambda t: t.value_counts().index[0]))
            .join(att.groupby("case").agg(pts_avec_LF=("pts_lf", "mean")))
            .query("tirs >= @MIN_TIRS").sort_values("tirs", ascending=False))
par_case
""")

md(r"""
## 2. La distance de tir

`distance` = distance du tireur au panier au moment du lâcher (en pieds ; 1 ft = 30,5 cm ; la ligne à 3 pts est à 22,1 ft = 6,75 m).
""")

code(r"""
fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 4.5))
bins = np.arange(0, 31, 1)
a1.hist([shots[~shots.three].distance * M, shots[shots.three].distance * M], bins=bins * M, stacked=True,
        color=[CAT[0], CAT[1]], edgecolor=SURF, linewidth=1, label=["tirs à 2 pts", "tirs à 3 pts"])
a1.axvline(22.15 * M, color=MUTED, ls="--", lw=1)
a1.text(22.4 * M, a1.get_ylim()[1] * 0.92, "ligne à 3 pts", fontsize=8.5, color=MUTED)
a1.set(xlabel="distance au panier (m)", ylabel="tirs", title="Où tire-t-on ?")
a1.legend(frameon=False)

band = pd.cut(shots.distance, np.arange(0, 32, 2))
g = shots.groupby(band, observed=True).agg(d=("distance", "median"), n=("id", "size"), pps=("pts", "mean"),
                                           xpts=("xpts", "mean"))
g = g[g.n >= 15]
a2.plot(g.d * M, g.pps, marker="o", ms=8, lw=2, color=CAT[0], label="points réels par tir")
a2.plot(g.d * M, g.xpts, marker="o", ms=8, lw=2, color=CAT[2], label="points attendus par tir (qualité des tirs créés)")
a2.axhline(shots.pts.mean(), color=GRAY, lw=1, ls=":")
a2.set(xlabel="distance au panier (m)", ylabel="points par tir", title="Ce que ça rapporte (tranches de 0,6 m, ≥ 15 tirs)")
a2.legend(frameon=False)
fig.tight_layout()
g.assign(distance_m=g.d * M)
""")

md(r"""
## 3. Le type de tir selon la distance et la zone

`complexShotType` (la colonne derrière les agrégats `cst_`). Les 7 types les plus fréquents ont une couleur, le reste est regroupé en « autres ».
""")

code(r"""
top = shots.complexShotType.value_counts().index[:7].tolist()
shots["type"] = np.where(shots.complexShotType.isin(top), shots.complexShotType, "autres")
shots["tranche"] = pd.cut(shots.distance, [0, 4, 10, 16, 22, 26, 95],
                          labels=["0-1,2 m (cercle)", "1,2-3 m", "3-4,9 m", "4,9-6,7 m", "6,7-7,9 m", "7,9 m et +"])
ct = pd.crosstab(shots.tranche, shots.type, normalize="index")[top + ["autres"]]
n_tr = shots.tranche.value_counts().reindex(ct.index)

fig, ax = plt.subplots(figsize=(13, 4.6))
left = np.zeros(len(ct))
for k, col in enumerate(ct.columns):
    color = CAT[k] if col != "autres" else GRAY
    ax.barh(range(len(ct)), ct[col], left=left, color=color, edgecolor=SURF, linewidth=2, label=col, height=0.7)
    for i, (l, v) in enumerate(zip(left, ct[col])):
        if v >= 0.08:
            ax.text(l + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=8.5, color="white")
    left += ct[col].to_numpy()
ax.set_yticks(range(len(ct)), [f"{t}  (n={n})" for t, n in zip(ct.index, n_tr)])
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.legend(ncol=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=9)
ax.set_title("Quel type de tir à quelle distance ?", loc="left", color=INK, pad=28)
""")

code(r"""
# même question par zone, avec la réussite et les points par tir de chaque combinaison
(shots.groupby(["zone", "complexShotType"])
      .agg(tirs=("id", "size"), reussite=("outcome", "mean"), pts_par_tir=("pts", "mean"), xpts=("xpts", "mean"))
      .query("tirs >= 10").sort_values(["zone", "tirs"], ascending=[True, False]))
""")

md(r"""
## 4. Les actions juste avant le tir — patterns de build-up

Pour chaque tir, on reprend toutes les actions nommées de la même *chance* (passes, picks, hand-offs, écrans, drives, postes, isolations, closeouts) **dans l'ordre du temps**, on fusionne les répétitions (passe, passe → passe), et on garde **les 3 dernières étapes**.

On compare les patterns avec les **points réels** (bruités sur 10 matchs) et les **points attendus SkillCorner** (`xpts`, plus stables : ils mesurent la qualité du tir obtenu, pas la chance au tir).

ℹ️ `closeout` est une action **défensive** : « closeout → tir » veut dire que le tireur a reçu le ballon pendant qu'un défenseur courait sur lui.
""")

code(r"""
actions = sequences.chance_actions()
chances = data.load_table("chances")
build = sequences.shot_buildups(shots, actions, chances, last_n=3)
shots = shots.merge(build, on="id")
# vue « attaque » : closeouts (action défensive) retirés, chaque écran garde son nom
actions_ecrans = sequences.simplify(actions, merge_screens=False, drop_closeouts=True)
build_e = sequences.shot_buildups(shots, actions_ecrans, chances, last_n=3)
shots = shots.merge(build_e[["id", "pattern", "context"]].rename(
    columns={"pattern": "pattern_ecrans", "context": "context_ecrans"}), on="id")

agg = lambda col: (shots.groupby(col).agg(tirs=("id", "size"), reussite=("outcome", "mean"),
                                          pts_par_tir=("pts", "mean"), xpts=("xpts", "mean"))
                   .sort_values("tirs", ascending=False))
display(agg("context"))
display(agg("last_action"))
""")

md(r"""
### Lire le graphique ci-dessous
- **Points attendus par tir** (barres) : pour chaque tir, SkillCorner estime la probabilité qu'il rentre (`shotQuality`, selon la position, la défense, le type de tir…) ; × 2 ou 3 = ce qu'un tireur moyen marquerait en moyenne. Moyenné sur tous les tirs du build-up, ça mesure **la qualité des tirs que cet enchaînement crée**.
- **Points marqués par tir** (points noirs) : ce qui a vraiment été marqué, divisé par le nombre de tirs (2 ou 3 si réussi, 0 sinon). Toutes équipes confondues, 10 matchs, **paniers seulement** (pas de lancers francs).
- ⚠️ Ici, ni l'un ni l'autre ne compte les **lancers francs** : ce sont les points attendus de SkillCorner (paniers seuls). Les build-ups qui attaquent le cercle provoquent plus de fautes, leur vraie valeur est donc un peu plus haute (≈ +0,06 point par tir au cercle, quasi rien à 3 pts — voir notebook 01, section 4 bis).
- L'écart entre les deux = adresse + chance. Sur 10 matchs, les points marqués sont bruités : **les points attendus jugent mieux le build-up**.
""")

code(r"""
MIN_N = 20         # ← nombre minimum de tirs pour afficher un pattern
pat = agg("pattern").query("tirs >= @MIN_N").sort_values("xpts")
fig, ax = plt.subplots(figsize=(11, 0.42 * len(pat) + 1.2))
ax.barh(range(len(pat)), pat.xpts, color=CAT[0], height=0.65, label="points attendus par tir (qualité des tirs créés)")
ax.scatter(pat.pts_par_tir, range(len(pat)), color=INK, s=40, zorder=3, label="points marqués par tir")
ax.axvline(shots.xpts.mean(), color=GRAY, ls=":", lw=1)
ax.set_yticks(range(len(pat)), [f"{p}  (n={n})" for p, n in zip(pat.index, pat.tirs)], fontsize=9)
ax.set(xlabel="points par tir", title=f"Build-ups les plus fréquents (≥ {MIN_N} tirs) — classés par qualité de tir obtenue")
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
save_fig(fig, FIG / "06_build_ups.png", dpi=150, bbox_inches="tight")
pat.sort_values("xpts", ascending=False)
""")

md(r"""
### Vue « attaque » : les build-ups sans les closeouts

Le **closeout** est une action de la *défense* (un défenseur qui court sur le receveur). En le retirant, le pattern ne décrit plus que ce que fait **l'attaque**, et chaque écran garde son nom : **pick** (écran pour le porteur), **handoff** (remise de la main à la main), **écran sans ballon** (pour libérer un joueur qui coupe) — définitions dans le lexique en haut du notebook.

On voit ainsi quel *type* d'écran crée les meilleurs tirs, par exemple « passe → pick → passe → tir » face à « passe → handoff → passe → tir » ou « passe → écran sans ballon → passe → tir ».

""")

code(r"""
print("part des tirs précédés d'au moins un… " + " · ".join(
    f"{a} {shots.sequence.map(lambda q: a in q).mean():.0%}" for a in ("pick", "écran sans ballon", "handoff")))
MIN_N_E = 15       # ← seuil de la vue simplifiée
pat_e = agg("pattern_ecrans").query("tirs >= @MIN_N_E").sort_values("xpts")
fig, ax = plt.subplots(figsize=(11, 0.42 * len(pat_e) + 1.2))
is_screen = pat_e.index.str.contains("|".join(sequences.SCREENS))
ax.barh(range(len(pat_e)), pat_e.xpts, color=[CAT[0] if v else GRAY for v in is_screen], height=0.65)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.scatter(pat_e.pts_par_tir, range(len(pat_e)), color=INK, s=40, zorder=3)
ax.axvline(shots.xpts.mean(), color=GRAY, ls=":", lw=1)
ax.set_yticks(range(len(pat_e)), [f"{p}  (n={n})" for p, n in zip(pat_e.index, pat_e.tirs)], fontsize=9)
ax.set(xlabel="points par tir", title=f"Build-ups de l'attaque, closeouts retirés (≥ {MIN_N_E} tirs) — classés par qualité de tir obtenue")
ax.legend(handles=[Patch(color=CAT[0], label="points attendus — avec écran"),
                   Patch(color=GRAY, label="points attendus — sans écran"),
                   Line2D([], [], marker="o", ls="", color=INK, label="points marqués par tir")],
          frameon=False, loc="lower right")
fig.tight_layout()
save_fig(fig, FIG / "07_build_ups_attaque.png", dpi=150, bbox_inches="tight")
pat_e.sort_values("xpts", ascending=False)
""")

md(r"""
### Zoom sur les drives : d'où viennent-ils, comment finissent-ils ?
""")

code(r"""
drives = data.load_table("drives")
display(pd.crosstab(drives.category, drives.endType, margins=True, margins_name="total"))
display(drives.groupby("category").agg(drives=("id", "size"), blowby=("blowby", "mean")).sort_values("drives", ascending=False))
""")

md(r"""
## 5. Le replay : recréer l'action à partir du tracking

`rejouer(shot_id)` lit le tracking de toute la *chance* qui mène au tir, et l'anime : attaquants en bleu (numéros de maillot), défenseurs en rouge, ballon en orange (il grossit quand il monte), tireur entouré. En haut à droite, la dernière action détectée par SkillCorner.

Le GIF est enregistré dans `figures/replays/` — réutilisable tel quel dans la vidéo d'une minute.
""")

code(r"""
frames_cache = tracking.frames_for_shots(data.load_shots())
signs = tracking.orientation_signs(data.load_shots(), frames_cache)
names = data.load_rosters().drop_duplicates("playerId").set_index("playerId").name
REPLAYS = FIG / "replays"
REPLAYS.mkdir(parents=True, exist_ok=True)

REFAIRE = False      # ← True pour regénérer les GIF déjà présents

def rejouer(shot_id, step=2, max_seconds=14, start=None, out_dir=None, name=None):
    path = (out_dir or REPLAYS) / f"{name or shot_id}.gif"
    if path.exists() and path.with_suffix(".mp4").exists() and not REFAIRE:   # déjà généré (≈ 30 s par replay)
        return path
    s = shots.set_index("id").loc[shot_id]
    ch = chances.set_index("id").loc[s.chanceId]
    earliest = int(s.startFrame) - max_seconds * tracking.FPS
    start = max(int(start), earliest) if start is not None else max(int(ch.startFrame), earliest)
    end = int(s.endFrame) + 12
    fr = animate.play_frames(s.gameId, start, end, step=step)
    sign = signs[(signs.gameId == s.gameId) & (signs.period == s.period) & (signs.offTeamId == s.offTeamId)].sign
    ev = actions[(actions.chanceId == s.chanceId) & (actions.frame >= start)]
    events = [(int(f), a + (f" ({d})" if d else "")) for f, a, d in zip(ev.frame, ev.action, ev.detail)]
    events.append((int(s.startFrame), f"TIR {'RÉUSSI' if s.outcome else 'MANQUÉ'} ({s.complexShotType})"))
    title = (f"{names.get(s.shooterId, '?')} · {s.pattern} · xPts {s.xpts:.2f}\n"
             f"match {s.gameId}")
    fig, anim = animate.animate_play(fr, s.offTeamId, int(sign.iloc[0]) if len(sign) else 1, events, title,
                                     shooter_id=s.shooterId, step=step)

    animate.save_gif(anim, path, step=step)
    animate.save_mp4(anim, path.with_suffix(".mp4"), step=step)        # avec lecture / pause
    plt.close(fig)
    return path

# exemple : un tir à 3 pts réussi après « pick → drive → passe »
SHOT_ID = shots[(shots.pattern == "pick → drive → passe → tir") & shots.outcome & shots.three].id.iloc[0]
display(Image(filename=rejouer(SHOT_ID)))
""")

md(r"""
## 5 bis. Un replay par build-up

Pour chaque build-up du graphique de la section 4, on choisit un **exemple typique** : le tir dont les points attendus sont **les plus proches de la moyenne du build-up**, parmi ceux où les 10 joueurs sont vus par la caméra. Le clip démarre 1 s avant la première des 3 étapes (au début de la transition ; 2,5 s avant un rebond offensif pour voir le tir raté), 8 s au maximum.

Deux galeries, à ouvrir dans le navigateur pour voir tous les replays côte à côte :
- vue détaillée : `figures/replays/build_ups/index.html`
- vue attaque (closeouts retirés, écrans détaillés) : `figures/replays/build_ups_attaque/index.html`
""")

code(r"""
import html
import unicodedata

BU_DIR = REPLAYS / "build_ups"
BU_DIR.mkdir(parents=True, exist_ok=True)
at_release = frames_cache.merge(
    data.load_shots()[["id", "gameId", "startFrame"]].rename(columns={"startFrame": "frameIdx"}), on=["gameId", "frameIdx"])
shots["n_detected"] = shots.id.map(at_release[at_release.playerId != -1].groupby("id").isDetected.sum())
ch_idx = chances.set_index("id")

def debut_build_up(s, acts, context, n_steps=3, avant=1.0):
    if context == "rebond offensif":                   # montrer le tir raté et le rebond
        return int(ch_idx.loc[s.chanceId].startFrame - 2.5 * tracking.FPS)
    if context == "transition":
        return int(ch_idx.loc[s.chanceId].startFrame - avant * tracking.FPS)
    ev = acts[(acts.chanceId == s.chanceId) & (acts.frame <= s.startFrame)].sort_values("frame")
    if ev.empty:
        return int(s.startFrame - 3 * tracking.FPS)
    step_id = (ev.action != ev.action.shift()).cumsum()   # passe, passe, pick -> étapes 1, 1, 2
    first_kept = step_id.unique()[-n_steps:][0]
    # dernière action de la première étape gardée (ex. la passe juste avant le pick, pas la remise en jeu)
    return int(ev.frame[step_id == first_kept].iloc[-1] - avant * tracking.FPS)

def slug(text):
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return t.replace(" -> ", "_").replace(" ", "-").replace("--", "-")

def galerie_build_ups(table, col, ctx_col, acts, out_dir, titre):
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, (pattern, row) in enumerate(table.sort_values("xpts", ascending=False).iterrows(), 1):
        pool = shots[(shots[col] == pattern) & (shots.n_detected == 10)]
        pool = pool if len(pool) else shots[shots[col] == pattern]
        ex = pool.iloc[(pool.xpts - row.xpts).abs().argsort().iloc[0]]
        name = f"{k:02d}_{slug(pattern)}"
        rejouer(ex.id, start=debut_build_up(ex, acts, ex[ctx_col]), max_seconds=8, out_dir=out_dir, name=name)
        rows.append({"rang": k, "build_up": pattern, "tirs": int(row.tirs), "pts_attendus": round(row.xpts, 2),
                     "pts_marques": round(row.pts_par_tir, 2), "exemple": ex.id,
                     "tir_exemple": f"{'réussi' if ex.outcome else 'manqué'} depuis {ex.case}, {ex.xpts:.2f} pts attendus · "
                                    f"détail : {ex.pattern}",
                     "gif": f"{name}.gif"})
    g = pd.DataFrame(rows)
    cards = "".join(
        f'<figure><video src="{html.escape(r.gif.replace(".gif", ".mp4"))}" controls loop muted playsinline preload="metadata" '
        f'aria-label="{html.escape(r.build_up)}"></video><figcaption>'
        f'<b>{r.rang}. {html.escape(r.build_up)}</b><br>{r.tirs} tirs · {r.pts_attendus:.2f} pts attendus · '
        f'{r.pts_marques:.2f} pts marqués par tir<br><span>exemple : {html.escape(r.tir_exemple)}</span></figcaption></figure>'
        for r in g.itertuples())
    page = (
        '<!doctype html><html lang="fr"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1"><title>Build-ups ACB</title><style>'
        'body{font-family:system-ui,sans-serif;background:#fcfcfb;color:#2b2a28;margin:16px}'
        'h1{font-size:20px}p{color:#6b6a66;max-width:70ch}'
        'main{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,440px),1fr));gap:16px}'
        'figure{margin:0;background:#fff;border:1px solid #e4e2dd;border-radius:8px;padding:8px}'
        'img,video{width:100%;height:auto}figcaption{font-size:13px;line-height:1.5}span{color:#6b6a66}'
        f'</style></head><body><h1>{html.escape(titre)}</h1>'
        '<p>Classés par points attendus par tir (qualité des tirs créés). Chaque exemple est un tir typique de son '
        'build-up. Joueurs creux = hors caméra, position estimée par SkillCorner. En haut à droite du replay : '
        "l'action détectée par SkillCorner, avec son nom détaillé (pick, handoff, écran sans ballon…).</p>"
        f'<main>{cards}</main></body></html>')
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    print("galerie :", out_dir / "index.html")
    return g

galerie = galerie_build_ups(pat, "pattern", "context", actions, BU_DIR,
                            "Un replay par build-up — Liga ACB 2025-26, 10 matchs")
galerie_e = galerie_build_ups(pat_e, "pattern_ecrans", "context_ecrans", actions_ecrans, REPLAYS / "build_ups_attaque",
                              "Un replay par build-up de l'attaque (closeouts retirés) — Liga ACB 2025-26, 10 matchs")
galerie_e
""")

code(r"""
# regarder un build-up précis : change le rang (colonne « rang » du tableau ci-dessus)
RANG = 3
display(Image(filename=REPLAYS / "build_ups_attaque" / galerie_e.set_index("rang").loc[RANG, "gif"]))
""")

md(r"""
## 6. À toi de jouer

- **Échiquier** : change `CASE` (3 ft = plus fin mais plus bruité, 7 ft = plus lisse).
- **Build-ups** : passe `last_n=2` ou `4` dans `shot_buildups`, baisse `MIN_N`.
- **Replay** : rejoue n'importe quel tir — par exemple le pire choix du notebook 02 — avec `rejouer("shot-114243-4-…")`. Les ids sont dans la colonne `id` de `shots`. Quelques idées :
  - `shots.sort_values("xpts").id.head()` → les pires tirs
  - `shots[shots.pattern == "transition → passe → tir"].id.head()` → des contre-attaques
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                "language_info": {"name": "python"}})
nbf.write(nb, OUT)
print("written", OUT)
