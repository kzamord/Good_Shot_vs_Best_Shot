import nbformat as nbf
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "06_build_ups_defensifs.ipynb"
cells = []
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from units import metres  # noqa: E402  (pieds -> pieds + mètres dans le texte)
md = lambda s: cells.append(nbf.v4.new_markdown_cell(metres(s.strip())))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 06 — Build-ups défensifs : quelles réponses de la défense font chuter les tirs ?

Le pendant défensif des build-ups du notebook 03. Pour chaque **chance** (une tentative de l'attaque), on reconstitue ce que **la défense** a fait, dans l'ordre :
- la **couverture sur pick** (`over`, `under`, `switch`, `ice`, `blitz`) ;
- la **couverture sur handoff** et sur **écran sans ballon** (`trail`, `whip`, `switch`…) ;
- les **closeouts**.

Définitions de chaque couverture : lexique du notebook 03.

**Ce qu'on mesure** : ce que la chance a rapporté à l'attaque, **pertes de balle comprises** (une perte = 0 point) :
- **points attendus concédés** = qualité des tirs concédés (`shotQuality` SkillCorner) + lancers francs concédés × réussite de la ligue. Peu bruité → c'est la mesure principale ;
- **points réellement concédés** (bruités sur 10 matchs) ;
- **taux de pertes provoquées**.

⚠️ **Piège de lecture** : la défense *réagit* à l'attaque. Un closeout arrive quand l'attaque a déjà fait tourner le ballon et créé un décalage : les chances avec closeout concèdent plus, mais ce n'est pas le closeout qui « coûte ». On compare donc surtout des **réponses à la même situation** (les couvertures d'un même pick entre elles).

On ne garde que les **attaques placées** (pas les transitions : la défense n'y est pas organisée).
""")

code(r"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shotvalue.io import save_fig
from shotvalue import court as C, data, sequences as sq

pd.set_option("display.precision", 3)
INK, MUTED, GRAY, SURF = "#2b2a28", "#6b6a66", "#b4b2ac", "#fcfcfb"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRAY,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
FIG = Path.cwd().parent / "figures"

shots = data.load_shots()
shots["case"] = C.chess_square(shots.x, shots.y)
dact = sq.defensive_actions()
ch = sq.chance_outcomes(shots).join(sq.defensive_buildups(dact))
ch = ch[(~ch.transition.astype(bool)) & (ch.outcome != "EPD")].copy()
ch["pattern"] = ch.pattern.fillna("aucune action défensive détectée")
# case du dernier tir concédé de la chance (vocabulaire de l'échiquier, notebook 03)
ch["case"] = shots.sort_values("startFrame").groupby("chanceId").case.last()
teams = data.load_rosters().drop_duplicates("teamId").set_index("teamId").teamName
ch["defense"] = ch.defTeamId.map(teams)

def bilan(g):
    return pd.Series({"chances": len(g), "pts_attendus": g.points_attendus.mean(),
                      "marge_95": 1.96 * g.points_attendus.std() / np.sqrt(len(g)),
                      "pts_reels": g.points.mean(), "pertes": g.perte.mean()})

print(f"{len(ch)} chances en attaque placée · {ch.points_attendus.mean():.3f} pt attendu concédé par chance · "
      f"{ch.perte.mean():.1%} de pertes")
""")

md(r"""
## 1. Chaque couverture, à situation égale

Pour chaque type d'écran, on prend la **dernière** couverture de la chance et on compare les couvertures **entre elles**. La barre d'erreur = marge du hasard à 95 % : deux couvertures dont les barres se chevauchent ne sont pas significativement différentes sur 10 matchs.
""")

code(r"""
families = {"pick": "Pick (sur le porteur)", "handoff": "Handoff (sur le receveur)",
            "écran sans ballon": "Écran sans ballon (sur le cutter)"}
rows = []
for fam, label in families.items():
    last = dact[dact.family == fam].groupby("chanceId").coverage.last()
    sub = ch.join(last.rename("couverture"), how="inner")
    t = sub.groupby("couverture").apply(bilan, include_groups=False)
    t = t[t.chances >= 15]
    rows.append(t.assign(famille=label))
cov = pd.concat(rows).reset_index()

fig, axes = plt.subplots(1, len(families), figsize=(16, 4.2), sharex=True)
for ax, (label, g) in zip(axes, cov.groupby("famille", sort=False)):
    g = g.sort_values("pts_attendus")
    ax.errorbar(g.pts_attendus, range(len(g)), xerr=g.marge_95, fmt="o", ms=9, color=CAT[0],
                ecolor=GRAY, elinewidth=2, capsize=0)
    ax.set_yticks(range(len(g)), [f"{c}  (n={int(n)})" for c, n in zip(g.couverture, g.chances)])
    ax.axvline(ch.points_attendus.mean(), color=GRAY, ls=":", lw=1)
    ax.set_title(label, loc="left", fontsize=11, color=INK)
    ax.set_xlabel("points attendus concédés par chance")
fig.suptitle("À gauche = la défense concède moins · barres = marge du hasard (95 %)", x=0.01, ha="left",
             color=MUTED, fontsize=10)
fig.tight_layout()
save_fig(fig, FIG / "11_couvertures.png", dpi=150, bbox_inches="tight")
cov.set_index(["famille", "couverture"]).sort_index()
""")

code(r"""
# même question pour le défenseur de l'écran sur les picks (soft = recule, show = sort brièvement…)
picks = sq.load_table("picks")
last_scr = picks.sort_values("frame").groupby("chanceId").scrDefType.last()
ch.join(last_scr.rename("defenseur_de_l_ecran"), how="inner").groupby("defenseur_de_l_ecran").apply(bilan, include_groups=False).query("chances >= 15")
""")

md(r"""
### Robustesse : quelle couverture attribuer à l'action ?

Une action peut contenir **plusieurs écrans du même type** (31 % des actions avec pick en ont au moins 2, 45 % pour les écrans sans ballon), avec des couvertures différentes. Ci-dessus on a pris la **dernière** (celle de l'écran le plus proche de la fin de l'action). On compare ici avec la **première**, et avec l'**écran direct** (celui qui débouche directement sur un tir, une passe décisive ou une faute — marqué par SkillCorner).

Ce qui compte, ce sont les **écarts entre couvertures** (les niveaux de la version « écran direct » sont plus hauts : ces écrans finissent presque toujours par un tir, rarement par une perte).
""")

code(r"""
specs = {"pick": ("picks", "bhrDefType"), "handoff": ("handoffs", "receiverDefType"),
         "écran sans ballon": ("off_ball_screens", "cutterDefType")}
rows = []
for fam, (table, col) in specs.items():
    t = sq.load_table(table).sort_values("frame")
    for version, ser in {"dernière": t.groupby("chanceId")[col].last(), "première": t.groupby("chanceId")[col].first(),
                         "écran direct": t[t.direct == True].groupby("chanceId")[col].last()}.items():
        j = ch.join(ser.rename("couverture"), how="inner")
        for cov_, g in j.groupby("couverture"):
            if len(g) >= 15:
                rows.append({"écran": fam, "couverture": cov_, "version": version, "n": len(g),
                             "pts": g.points_attendus.mean(), "marge": 1.96 * g.points_attendus.std() / np.sqrt(len(g))})
R = pd.DataFrame(rows)
comps = [("pick", "switch", "over"), ("pick", "switch", "under"), ("handoff", "switch", "under"),
         ("écran sans ballon", "trail", "whip"), ("écran sans ballon", "switch", "trail")]
out_rows = []
for fam, a, b in comps:
    for version in ("dernière", "première", "écran direct"):
        x = R[(R["écran"] == fam) & (R.version == version)].set_index("couverture")
        if a in x.index and b in x.index:
            out_rows.append({"comparaison": f"{fam} : {a} plutôt que {b}", "version": version,
                             "écart": x.pts[a] - x.pts[b], "marge": float(np.hypot(x.marge[a], x.marge[b])),
                             "n": f"{int(x.n[a])} / {int(x.n[b])}"})
robust = pd.DataFrame(out_rows)
robust["significatif"] = np.where(robust["écart"].abs() > robust.marge, "oui", "non")
robust.pivot(index="comparaison", columns="version", values="écart").round(2)
""")

md(r"""
**Lecture** : le **sens** de chaque écart est le même dans les trois versions (switch moins coûteux face au pick et au handoff, trail moins coûteux que whip sur écran sans ballon, switch plus coûteux sur écran sans ballon). Les ampleurs restent dans la marge du hasard : des tendances **cohérentes**, qui ne dépendent pas de la façon d'attribuer la couverture.
""")

md(r"""
## 2. Les build-ups défensifs

Les **3 dernières réponses** de la défense dans la chance (répétitions fusionnées), classées de la plus efficace (en haut) à la moins efficace. La colonne `case` donne la case de l'échiquier d'où part le plus souvent le tir concédé.
""")

code(r"""
MIN_N = 20
pat = ch.groupby("pattern").apply(bilan, include_groups=False)
pat["case_typique"] = ch.groupby("pattern").case.agg(lambda c: c.dropna().value_counts().index[0] if c.notna().any() else "")
pat = pat[pat.chances >= MIN_N].sort_values("pts_attendus")

fig, ax = plt.subplots(figsize=(11, 0.45 * len(pat) + 1.4))
ax.errorbar(pat.pts_attendus, range(len(pat)), xerr=pat.marge_95, fmt="o", ms=9, color=CAT[0], ecolor=GRAY,
            elinewidth=2, label="points attendus concédés (± marge 95 %)")
ax.scatter(pat.pts_reels, range(len(pat)), marker="x", s=50, color=INK, label="points réellement concédés", zorder=3)
ax.axvline(ch.points_attendus.mean(), color=GRAY, ls=":", lw=1)
ax.set_yticks(range(len(pat)), [f"{p}  (n={int(n)})" for p, n in zip(pat.index, pat.chances)], fontsize=9)
ax.invert_yaxis()
ax.set(xlabel="points concédés par chance", title=f"Build-ups défensifs (≥ {MIN_N} chances) — en haut, la défense concède le moins")
ax.legend(frameon=False, loc="lower right", fontsize=9)
fig.tight_layout()
save_fig(fig, FIG / "12_build_ups_defensifs.png", dpi=150, bbox_inches="tight")
pat
""")

md(r"""
**Lecture.**
- Une chance **sans action défensive détectée** (l'attaque n'a même pas eu besoin d'un écran) est courte : tir rapide ou perte.
- Les build-ups qui **finissent par un closeout** concèdent plus : c'est le symptôme d'un décalage déjà créé (le ballon a tourné, un défenseur doit courir), pas la cause.
- Comparer `écran sans ballon · trail` et `écran sans ballon · whip`, ou `pick · over` et `pick · switch` : ce sont des **choix** de la défense face à la même action — c'est là que la comparaison est la plus juste.
""")

md(r"""
## 2 bis. Un replay par build-up défensif

Pour chaque build-up défensif du graphique ci-dessus, une **chance typique** : celle dont les points attendus concédés sont les plus proches de la moyenne du build-up. Le clip démarre 1,5 s avant la première des 3 réponses défensives (9 s au maximum) et s'arrête à la fin de la chance.

En haut à droite : la réponse défensive détectée par SkillCorner au moment où elle arrive (`pick · over`, `écran sans ballon · trail`, `closeout`…), puis l'**issue** de la chance (tir réussi / manqué et sa case de l'échiquier, perte de balle, faute). Attaquants en bleu, défenseurs en rouge, joueurs creux = hors caméra.

Galerie à ouvrir dans le navigateur : `figures/replays/build_ups_defensifs/index.html`.
""")

code(r"""
import unicodedata
from shotvalue import animate, tracking

REFAIRE = False          # ← True pour regénérer les GIF déjà présents
OUT_DEF = FIG / "replays" / "build_ups_defensifs"
OUT_DEF.mkdir(parents=True, exist_ok=True)
signs = tracking.orientation_signs(shots, tracking.frames_for_shots(shots))
cht = data.load_table("chances").set_index("id")
last_shot = shots.sort_values("startFrame").groupby("chanceId").tail(1).set_index("chanceId")
rost = data.load_rosters()
rost["playerId"] = rost.playerId.map(lambda q: data.canonical_ids().get(q, q))
pname = rost.drop_duplicates("playerId").set_index("playerId").name
FPS = tracking.FPS

def issue(cid):
    if cid in last_shot.index:
        s = last_shot.loc[cid]
        txt = "FAUTE SUR TIR" if s.fouled and not s.outcome else ("TIR RÉUSSI" if s.outcome else "TIR MANQUÉ")
        return int(s.startFrame), f"{txt} depuis {s.case} ({s.complexShotType})", s.shooterId
    o = ch.loc[cid].outcome
    label = {"TO": "PERTE DE BALLE", "FOU": "FAUTE", "Out of Bounds": "BALLON DEHORS", "JMP": "ENTRE-DEUX"}.get(o, o)
    return int(cht.loc[cid].endFrame), label, None

def debut(cid, n_steps=3, avant=1.5):
    ev = dact[dact.chanceId == cid].sort_values("frame")
    c = cht.loc[cid]
    if ev.empty:
        return int(c.startFrame - avant * FPS)
    step = (ev.action != ev.action.shift()).cumsum()
    first_kept = step.unique()[-n_steps:][0]
    return int(ev.frame[step == first_kept].iloc[0] - avant * FPS)

def slug(text):
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return "".join(ch_ if ch_.isalnum() else "-" for ch_ in t).strip("-").replace("--", "-")[:60]

items, rows = [], []
for k, (pattern, row) in enumerate(pat.iterrows(), 1):
    pool = ch[ch.pattern == pattern]
    pool = pool[cht.reindex(pool.index).usable.fillna(False).astype(bool)] if cht.reindex(pool.index).usable.any() else pool
    cid = (pool.points_attendus - row.pts_attendus).abs().idxmin()
    c, chance = cht.loc[cid], ch.loc[cid]
    end_frame, end_label, shooter = issue(cid)
    end = int(c.endFrame) + 12
    start = max(debut(cid), end - 9 * FPS)
    ev = dact[(dact.chanceId == cid) & (dact.frame >= start)]
    events = [(int(f), a) for f, a in zip(ev.frame, ev.action)] + [(end_frame, end_label)]
    sg = signs[(signs.gameId == c.gameId) & (signs.period == c.period) & (signs.offTeamId == c.offTeamId)].sign
    title = (f"Défense : {chance.defense} · {pattern}\n"
             f"chance typique : {chance.points_attendus:.2f} pt attendu concédé (moyenne du build-up {row.pts_attendus:.2f})")
    name = f"{k:02d}_{slug(pattern)}.gif"
    animate.replay_window(c.gameId, start, end, c.offTeamId, int(sg.iloc[0]) if len(sg) else 1, events, title,
                          OUT_DEF / name, shooter_id=shooter, refaire=REFAIRE)
    items.append({"gif": name, "video": name.replace(".gif", ".mp4"), "heading": f"{k}. {pattern}",
                  "lines": [f"{int(row.chances)} chances · {row.pts_attendus:.2f} pt attendu concédé · "
                            f"{row.pertes:.0%} de pertes provoquées",
                            f"exemple : défense {chance.defense} · issue : {end_label.lower()}"]})
    rows.append({"rang": k, "build_up_defensif": pattern, "chances": int(row.chances),
                 "pts_attendus": round(row.pts_attendus, 2), "exemple": cid, "issue": end_label, "gif": name})

animate.write_gallery(items, OUT_DEF, "Un replay par build-up défensif — Liga ACB 2025-26, 10 matchs",
                      "Classés de la défense qui concède le moins (en haut) à celle qui concède le plus. "
                      "Chaque exemple est une chance typique de son build-up. Bleu = attaque, rouge = défense, "
                      "joueurs creux = hors caméra (position estimée par SkillCorner).")
galerie_def = pd.DataFrame(rows)
print("galerie :", OUT_DEF / "index.html")
galerie_def
""")

code(r"""
from IPython.display import Image, display
RANG = 1          # ← rang du build-up défensif à afficher (tableau ci-dessus)
display(Image(filename=OUT_DEF / galerie_def.set_index("rang").loc[RANG, "gif"]))
""")

md(r"""
## 3. Et la défense de zone ? (piste exploratoire)

SkillCorner **n'étiquette pas** la défense de zone. Une signature possible : en zone, chaque défenseur garde une **portion du terrain**, donc le joueur qu'il surveille (`matchups`) **change souvent, sans écran**. En individuelle, ces changements viennent surtout des *switchs* sur écran.

**Indice de zone** = changements de joueur surveillé non expliqués par un switch sur écran, pour 10 secondes de chance.

⚠️ C'est une **hypothèse**, pas une détection : beaucoup de changements, c'est aussi le signe d'une défense désorganisée par une longue action. Pour la confirmer il faudrait vérifier que les défenseurs restent attachés à des zones du terrain plutôt qu'à leurs joueurs (piste pour la suite).
""")

code(r"""
mu = sq.load_table("matchups").sort_values(["chanceId", "defPlayerId", "startFrame"])
mu["prev"] = mu.groupby(["chanceId", "defPlayerId"]).offPlayerId.shift()
changes = (mu.prev.notna() & (mu.prev != mu.offPlayerId)).groupby(mu.chanceId).sum()
switches = dact[dact.coverage == "switch"].groupby("chanceId").size()
cht = data.load_table("chances").set_index("id")
duree = ((cht.endFrame - cht.startFrame) / 25).clip(lower=3)
ch["indice_zone"] = ((changes.reindex(ch.index).fillna(0) - 2 * switches.reindex(ch.index).fillna(0)).clip(lower=0)
                     / duree.reindex(ch.index) * 10)

par_equipe = ch.groupby("defense").agg(chances=("points", "size"), indice_zone=("indice_zone", "mean"),
                                       pts_attendus=("points_attendus", "mean"), pertes=("perte", "mean"))
display(par_equipe.sort_values("indice_zone", ascending=False))
ch["profil"] = pd.qcut(ch.indice_zone.rank(method="first"), 3, labels=["individuelle stricte", "intermédiaire", "« zone » ?"])
ch.groupby("profil", observed=True).apply(bilan, include_groups=False)
""")

md(r"""
## 4. À retenir

- **Les couvertures de pick** : à situation égale, les écarts entre `over`, `under` et `switch` restent dans la marge du hasard sur 10 matchs — la méthode est prête, l'échantillon est trop petit pour trancher. À dire clairement.
- **Les build-ups défensifs** décrivent surtout *comment* une chance se termine (closeout = décalage déjà créé). Pour juger une réponse défensive, il faut la comparer à ses alternatives face à la **même** action.
- **La zone** n'est pas étiquetée ; l'indice proposé est une piste, confondue avec le désordre défensif.
- Lien avec le notebook 05 : là on jugeait chaque **aide** à l'instant du tir sur toutes les options ; ici on regarde l'enchaînement des **réponses** sur toute la chance.

**À toi de jouer** : change `MIN_N`, ou remplace `last` par `first` dans la section 1 (la *première* couverture de la chance au lieu de la dernière).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                "language_info": {"name": "python"}})
nbf.write(nb, OUT)
print("written", OUT)
