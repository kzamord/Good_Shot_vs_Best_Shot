import nbformat as nbf
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "07_tactiques_defensives.ipynb"
cells = []
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from units import metres  # noqa: E402  (pieds -> pieds + mètres dans le texte)
md = lambda s: cells.append(nbf.v4.new_markdown_cell(metres(s.strip())))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 07 — Tactiques : individuelle ou zone, et quelle attaque marche contre quoi

**Objectif final** : un tableau croisé **tactique offensive × tactique défensive** — « pick-and-roll contre zone 2-3 : X points par action », « isolation contre individuelle : Y »…

**Problème** : SkillCorner n'étiquette ni la zone, ni l'individuelle, ni la forme de la zone. On les **déduit du tracking**, puis on fait **valider la détection à l'aveugle par un coach**.

1. **Détecter individuelle / zone** : quand un attaquant traverse le terrain (≥ 15 ft) sans être impliqué dans un écran, son défenseur (affecté par SkillCorner en début d'action) le suit-il (individuelle) ou le laisse-t-il à un coéquipier (zone) ?
2. **Étiquetage à l'aveugle** : 30 clips mélangés (20 candidates « zone », 10 « individuelle »), notés par Kevin sans connaître la réponse.
3. **Comparer** la détection aux étiquettes du coach, puis régler la forme de zone (2-3, 3-2, 1-3-1) sur ses réponses.
4. **Le tableau croisé** attaque × défense (provisoire tant que l'étape 3 n'est pas faite).
""")

code(r"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display

from shotvalue.io import replace_with_retry, save_fig
from shotvalue import animate, data, sequences as sq, tactics as T, tracking

pd.set_option("display.precision", 2)
INK, MUTED, GRAY, SURF = "#2b2a28", "#6b6a66", "#b4b2ac", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRAY,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
ROOT = Path.cwd().parent
FIG, LAB = ROOT / "figures", ROOT / "etiquetage"

shots = data.load_shots()
signs = tracking.orientation_signs(shots, tracking.frames_for_shots(shots))
chances = T.halfcourt_chances()                       # attaques placées d'au moins 4 s
pos = T.sample_positions(chances, signs)              # positions toutes les 0,4 s (cache)
det = T.abandon_rate(pos, chances)
teams = data.load_rosters().drop_duplicates("teamId").set_index("teamId").teamName
det["defense"] = det.index.map(chances.set_index("id").defTeamId).map(teams)
print(f"{len(chances)} attaques placées · {len(det)} avec au moins un attaquant mobile hors écran")
det.defense_detectee.value_counts()
""")

md("## 1. La détection, équipe par équipe")

code(r"""
par_equipe = (det.groupby("defense").agg(actions=("taux_abandon", "size"), taux_abandon_moyen=("taux_abandon", "mean"),
                                         part_zone=("defense_detectee", lambda d: (d == "zone ?").mean()))
              .sort_values("part_zone", ascending=False))
par_equipe
""")

md(r"""
## 2. L'étiquetage à l'aveugle (pour Kevin)

30 clips, **mélangés au hasard**, numérotés de 01 à 30. Ni le titre ni le nom du fichier ne disent ce que le détecteur a trouvé. La clé est rangée à part dans `cache/` — ne pas l'ouvrir avant d'avoir répondu.

- Regarder les clips : `etiquetage/index.html` (dans le navigateur).
- Répondre : `etiquetage/Etiquetage_defense.xlsx` (listes déroulantes).

La feuille n'est **jamais écrasée** si elle existe déjà (pour ne pas perdre tes réponses).
""")

code(r"""
rng = np.random.default_rng(7)
pool_zone = det[(det.defense_detectee == "zone ?") & (det.attaquants_mobiles >= 2)]
if len(pool_zone) < 20:
    pool_zone = det[det.defense_detectee == "zone ?"]
pool_man = det[(det.defense_detectee == "individuelle") & (det.attaquants_mobiles >= 2)]
pick = pd.concat([pool_zone.sample(20, random_state=7), pool_man.sample(10, random_state=7)])
pick = pick.iloc[rng.permutation(len(pick))]
pick["clip"] = [f"{k:02d}" for k in range(1, len(pick) + 1)]

KEY = ROOT / "cache" / "etiquetage_cle.csv"
if KEY.exists():                       # même tirage que la première fois
    pick = pd.read_csv(KEY, dtype={"clip": str}).set_index("chanceId")
else:
    pick[["clip", "defense_detectee", "taux_abandon", "attaquants_mobiles"]].rename_axis("chanceId").to_csv(KEY)

CLIPS = LAB / "clips"
CLIPS.mkdir(parents=True, exist_ok=True)
ch_idx = chances.set_index("id")
for cid, r in pick.iterrows():
    c = ch_idx.loc[cid]
    start, end = int(max(c.start, c.end - 12 * tracking.FPS)), int(c.end + tracking.FPS // 2)
    sg = signs[(signs.gameId == c.gameId) & (signs.period == c.period) & (signs.offTeamId == c.offTeamId)].sign
    animate.replay_window(c.gameId, start, end, c.offTeamId, int(sg.iloc[0]) if len(sg) else 1, [],
                          f"Clip {r['clip']} — regarde la défense (rouge) : individuelle ou zone ?",
                          CLIPS / f"clip_{r['clip']}.gif")

animate.write_gallery([{"gif": f"clips/clip_{c}.gif", "video": f"clips/clip_{c}.mp4", "heading": f"Clip {c}",
                        "lines": ["Défense en rouge."]}
                       for c in sorted(pick["clip"])], LAB, "Étiquetage à l'aveugle — défense individuelle ou zone ?",
                      "Pour chaque clip, note dans Etiquetage_defense.xlsx ce que fait la DÉFENSE (en rouge). "
                      "Joueurs creux = hors caméra (position estimée).")
print("clips :", len(list(CLIPS.glob("clip_*.gif"))), "· galerie :", LAB / "index.html")
""")

code(r"""
# la feuille de réponses (créée une seule fois)
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

SHEET = LAB / "Etiquetage_defense.xlsx"
CHOIX = ["Individuelle", "Zone 2-3", "Zone 3-2", "Zone 1-3-1", "Zone (autre forme)", "Match-up / mixte", "Je ne sais pas"]
if not SHEET.exists():
    wb = Workbook()
    ws = wb.active
    ws.title = "Consignes"
    for i, line in enumerate([
        "Étiquetage à l'aveugle de la défense",
        "1. Ouvre etiquetage/index.html dans ton navigateur : 30 clips numérotés.",
        "2. Pour chaque clip, regarde la DÉFENSE (en rouge) et choisis dans l'onglet « Clips » (liste déroulante) :",
        "   Individuelle · Zone 2-3 · Zone 3-2 · Zone 1-3-1 · Zone (autre forme) · Match-up / mixte · Je ne sais pas",
        "3. Indique ta confiance (Sûr / Probable / Doute) et un commentaire si besoin.",
        "Exemple : Clip 00 · Zone 2-3 · Probable · « 2 défenseurs hauts qui glissent avec le ballon, 3 bas ».",
        "Ne pas ouvrir cache/etiquetage_cle.csv avant d'avoir terminé.",
    ], 1):
        ws.cell(i, 1, line).font = Font(name="Arial", size=11, bold=(i == 1))
    ws.column_dimensions["A"].width = 110
    ws2 = wb.create_sheet("Clips")
    head = ["Clip", "Fichier", "Défense (ta réponse)", "Confiance", "Commentaire"]
    for j, h in enumerate(head, 1):
        c = ws2.cell(1, j, h)
        c.font, c.fill = Font(name="Arial", bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F3864")
    dv1 = DataValidation(type="list", formula1='"' + ",".join(CHOIX) + '"', allow_blank=True)
    dv2 = DataValidation(type="list", formula1='"Sûr,Probable,Doute"', allow_blank=True)
    ws2.add_data_validation(dv1)
    ws2.add_data_validation(dv2)
    for i, c in enumerate(sorted(pick["clip"]), 2):
        ws2.cell(i, 1, c).font = Font(name="Arial")
        ws2.cell(i, 2, f"clips/clip_{c}.gif").font = Font(name="Arial", color="595959")
        for j in (3, 4):
            ws2.cell(i, j).fill = PatternFill("solid", fgColor="FFFF00")
        dv1.add(ws2.cell(i, 3))
        dv2.add(ws2.cell(i, 4))
    for col, w in zip("ABCDE", (6, 22, 24, 12, 60)):
        ws2.column_dimensions[col].width = w
    tmp = SHEET.with_name(".etiquetage.tmp.xlsx")
    wb.save(tmp)
    replace_with_retry(tmp, SHEET)
    print("feuille créée :", SHEET)
else:
    print("feuille déjà présente, non modifiée :", SHEET)
""")

md(r"""
## 3. Comparer la détection à tes réponses

À relancer une fois la feuille remplie. On regarde : sur les clips où tu as répondu, le détecteur est-il d'accord avec toi (individuelle vs zone) ?
""")

code(r"""
ans = pd.read_excel(SHEET, sheet_name="Clips", dtype={"Clip": str})
ans = ans[ans["Défense (ta réponse)"].notna()]
if ans.empty:
    print("Pas encore de réponses dans", SHEET.name, "— remplis la feuille puis relance cette cellule.")
else:
    famille = lambda a: "zone ?" if str(a).startswith("Zone") else {"Individuelle": "individuelle",
                                                                    "Match-up / mixte": "mixte"}.get(a)
    key = pd.read_csv(KEY, dtype={"clip": str})
    cmp_ = ans.merge(key, left_on="Clip", right_on="clip")
    cmp_["coach"] = cmp_["Défense (ta réponse)"].map(famille)
    sure = cmp_[cmp_.coach.notna()]
    display(pd.crosstab(sure.coach, sure.defense_detectee, margins=True, margins_name="total")
            .rename_axis(index="coach ↓ / détecteur →"))
    ok = (sure.coach == sure.defense_detectee).mean()
    print(f"accord détecteur / coach : {ok:.0%} sur {len(sure)} clips étiquetés")
    display(cmp_[["Clip", "Défense (ta réponse)", "Confiance", "defense_detectee", "taux_abandon", "Commentaire"]])
""")

md(r"""
## 4. Première version du tableau croisé (détecteur « abandon », abandonné — gardée pour mémoire)

**Tactique offensive** d'une action = la dernière action nommée que l'attaque a jouée : **poste bas**, **isolation**, **pick-and-roll**, **handoff**, **écrans sans ballon (passe + écran)** ; sans aucune : **circulation de balle** (≥ 3 passes) ou **attaque directe**.

**Tactique défensive** = la détection ci-dessus (individuelle / zone ? / mixte). Les formes 2-3, 3-2, 1-3-1 viendront après ton étiquetage.

**Valeur** = points **réellement marqués** par action (paniers + lancers francs, pertes = 0) et points **attendus** (qualité des tirs obtenus). Cases avec moins de `MIN_N` actions : grisées, trop peu pour conclure.
""")

code(r"""
MIN_N = 15
acts = sq.chance_actions()
off = T.offensive_tactic(acts)
out = sq.chance_outcomes(shots)
tab = det[["defense_detectee"]].join(off).join(out[["points", "points_attendus", "perte"]])
tab["tactique_offensive"] = tab.tactique_offensive.fillna("attaque directe")

def cell(g):
    return pd.Series({"n": len(g), "points": g.points.mean(), "attendus": g.points_attendus.mean(),
                      "marge": 1.96 * g.points.std() / np.sqrt(len(g)) if len(g) > 1 else np.nan,
                      "pertes": g.perte.mean()})

croise = tab.groupby(["tactique_offensive", "defense_detectee"]).apply(cell, include_groups=False)
ordre_def = ["individuelle", "mixte", "zone ?"]
ordre_off = tab.tactique_offensive.value_counts().index.tolist()
P = croise.points.unstack().reindex(index=ordre_off, columns=ordre_def)
N = croise.n.unstack().reindex(index=ordre_off, columns=ordre_def).fillna(0).astype(int)
A = croise.attendus.unstack().reindex(index=ordre_off, columns=ordre_def)

fig, ax = plt.subplots(figsize=(9, 0.6 * len(ordre_off) + 1.6))
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
div = LinearSegmentedColormap.from_list("div", ["#b3261e", "#e66767", "#f0efec", "#5598e7", "#104281"])
shown = P.where(N >= MIN_N)
ax.imshow(shown.to_numpy(float), cmap=div, norm=TwoSlopeNorm(tab.points.mean(), 0.4, 1.4), aspect="auto")
for i in range(len(ordre_off)):
    for j in range(len(ordre_def)):
        n = N.iat[i, j]
        if n == 0:
            continue
        txt = f"{P.iat[i, j]:.2f}\n(n={n})" if n >= MIN_N else f"trop peu\n(n={n})"
        ax.text(j, i, txt, ha="center", va="center", fontsize=9, color=INK if n >= MIN_N else MUTED)
ax.set_xticks(range(len(ordre_def)), ["individuelle", "mixte", "zone (détectée)"])
ax.set_yticks(range(len(ordre_off)), ordre_off)
ax.set_title("Points marqués par action — tactique offensive × défense (provisoire)", loc="left", color=INK)
for s in ax.spines.values():
    s.set_visible(False)
fig.tight_layout()
save_fig(fig, FIG / "13_attaque_vs_defense_v1_abandonnee.png", dpi=150, bbox_inches="tight")
display(croise.round(2))
""")

md(r"""
**Lecture** : chaque case donne les points marqués en moyenne par action, toutes équipes confondues, sur les attaques placées des 10 matchs. Le tableau détaillé ajoute les points attendus, la marge du hasard et les pertes.

⚠️ Avec 10 matchs, la colonne « zone » contient peu d'actions : la plupart des cases resteront grisées ou dans la marge du hasard. La méthode, elle, est prête ; les données supplémentaires promises aux finalistes la rendraient pleinement exploitable.
""")

md(r"""
## 5. Ce que le premier tour a appris

- Le détecteur « abandon » est **d'accord avec le coach 52 % du temps** : autant que le hasard → abandonné.
- Deux signaux séparent les étiquettes du coach : la **distance du défenseur à son joueur attribué** (zone ≈ 8,9 ft, individuelle ≈ 7,3) et les **changements de joueur surveillé** (zone ≈ 3,3 / 10 s, individuelle ≈ 1,3).
- Appliqué à toutes les attaques placées, le modèle calibré sur ces étiquettes trouve ≈ 43 % de zone : trop. Hypothèses : échantillon non représentatif, et/ou **individuelle avec switchs** confondue avec de la zone.

## 6. Deuxième tour d'étiquetage

- **20 clips tirés au hasard** parmi toutes les attaques placées (hors premier tour) → donnera la vraie fréquence de la zone.
- Nouvelle catégorie **« Individuelle avec switchs »** (échanges sur écran, puis chacun suit son nouveau joueur) vs **« Zone »** (chacun garde une portion du terrain ; un coupeur sans écran n'est suivi par personne).
- Dans chaque clip, les **écrans** s'affichent en haut à droite quand ils arrivent, avec la réponse défensive détectée (`pick · switch`…).
- Une **proposition** de réponse avec ses raisons, à **confirmer ou corriger** (regarder le clip d'abord, lire la proposition ensuite, pour limiter l'ancrage).

Fichiers : `etiquetage/tour2/index.html` (clips + propositions) et `etiquetage/tour2/Etiquetage_defense_tour2.xlsx`.
""")

code(r"""
TOUR2 = LAB / "tour2"
(TOUR2 / "clips").mkdir(parents=True, exist_ok=True)
Z = T.zone_features(pos, chances).join(T.screen_switches()).fillna({"switchs_ecran": 0})

# étiquettes du premier tour -> modèle P(zone)
ans1 = pd.read_excel(SHEET, sheet_name="Clips", dtype={"Clip": str})
key1 = pd.read_csv(KEY, dtype={"clip": str})
lab1 = key1.merge(ans1, left_on="clip", right_on="Clip").set_index("chanceId")
lab1 = lab1[lab1["Défense (ta réponse)"].isin(CHOIX[:6])]
y1 = lab1["Défense (ta réponse)"].str.startswith("Zone").astype(int)
zone_model = T.fit_zone_model(Z.loc[lab1.index], y1)
Z["p_zone"] = zone_model.predict_proba(Z[T.ZONE_FEATURES])[:, 1]

KEY2 = ROOT / "cache" / "etiquetage_tour2_cle.csv"
if KEY2.exists():
    pick2 = pd.read_csv(KEY2, dtype={"clip": str}).set_index("chanceId")
else:
    pool = Z.drop(index=[c for c in lab1.index.union(key1.chanceId) if c in Z.index])
    pick2 = pool.sample(20, random_state=11).copy()
    props = [T.propose_defense(r) for _, r in pick2.iterrows()]
    pick2["proposition"], pick2["pourquoi"] = [a for a, _ in props], [b for _, b in props]
    pick2["clip"] = [f"{k:02d}" for k in range(1, len(pick2) + 1)]
    pick2.rename_axis("chanceId").to_csv(KEY2)

dact = sq.defensive_actions()
screens = dact[dact.family != "closeout"]
for cid, r in pick2.iterrows():
    c = ch_idx.loc[cid]
    start, end = int(max(c.start, c.end - 12 * tracking.FPS)), int(c.end + tracking.FPS // 2)
    sg = signs[(signs.gameId == c.gameId) & (signs.period == c.period) & (signs.offTeamId == c.offTeamId)].sign
    ev = screens[(screens.chanceId == cid) & (screens.frame >= start)]
    animate.replay_window(c.gameId, start, end, c.offTeamId, int(sg.iloc[0]) if len(sg) else 1,
                          [(int(f), a) for f, a in zip(ev.frame, ev.action)],
                          f"Tour 2 · clip {r['clip']} — défense en rouge (écrans affichés en haut à droite)",
                          TOUR2 / "clips" / f"clip_{r['clip']}.gif")

animate.write_gallery(
    [{"gif": f"clips/clip_{r['clip']}.gif", "video": f"clips/clip_{r['clip']}.mp4", "heading": f"Clip {r['clip']}",
      "lines": [f"Proposition : {r['proposition']}", f"Pourquoi : {r['pourquoi']}"]}
     for _, r in pick2.sort_values("clip").iterrows()],
    TOUR2, "Deuxième tour — individuelle, individuelle avec switchs, ou zone ?",
    "Regarde d'abord le clip, fais-toi ton avis, puis lis la proposition. Confirme ou corrige dans "
    "Etiquetage_defense_tour2.xlsx. Défense en rouge ; écrans affichés en haut à droite quand ils arrivent.")

SHEET2 = TOUR2 / "Etiquetage_defense_tour2.xlsx"
CHOIX2 = ["Individuelle", "Individuelle avec switchs", "Zone", "Mixte / je ne sais pas"]
FORMES = ["zone 2-3", "zone 3-2", "zone 1-3-1", "autre forme", "je ne sais pas"]   # pas "2-3" : Excel en fait une date
if not SHEET2.exists():
    wb = Workbook()
    ws = wb.active
    ws.title = "Consignes"
    for i, line in enumerate([
        "Deuxième tour d'étiquetage — 20 clips tirés au hasard",
        "1. Ouvre etiquetage/tour2/index.html : regarde le clip, fais-toi ton avis, PUIS lis la proposition.",
        "2. Dans l'onglet « Clips », colonne jaune « Ta réponse » : confirme ou corrige.",
        "   Individuelle = chacun suit son joueur partout.",
        "   Individuelle avec switchs = des échanges de joueurs SUR LES ÉCRANS, puis chacun suit son nouveau joueur.",
        "   Zone = chacun garde une portion du terrain ; un coupeur sans écran n'est suivi par personne.",
        "3. Si zone : indique la forme (2-3, 3-2, 1-3-1…). Puis ta confiance et un commentaire si besoin.",
        "Exemple : Clip 00 · Proposition Zone · Ta réponse Individuelle avec switchs · Sûr · « 2 switchs sur pick, sinon chacun suit ».",
    ], 1):
        ws.cell(i, 1, line).font = Font(name="Arial", size=11, bold=(i == 1))
    ws.column_dimensions["A"].width = 120
    ws2 = wb.create_sheet("Clips")
    head = ["Clip", "Fichier", "Proposition", "Pourquoi", "Ta réponse", "Forme (si zone)", "Confiance", "Commentaire"]
    for j, h in enumerate(head, 1):
        c = ws2.cell(1, j, h)
        c.font, c.fill = Font(name="Arial", bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F3864")
    dvs = [DataValidation(type="list", formula1='"' + ",".join(v) + '"', allow_blank=True)
           for v in (CHOIX2, FORMES, ["Sûr", "Probable", "Doute"])]
    for dv in dvs:
        ws2.add_data_validation(dv)
    for i, (_, r) in enumerate(pick2.sort_values("clip").iterrows(), 2):
        for j, v in enumerate([r["clip"], f"clips/clip_{r['clip']}.gif", r["proposition"], r["pourquoi"]], 1):
            ws2.cell(i, j, v).font = Font(name="Arial", color="595959" if j in (2, 4) else "000000")
            ws2.cell(i, j).alignment = Alignment(wrap_text=True, vertical="top")
        for j, dv in zip((5, 6, 7), dvs):
            ws2.cell(i, j).fill = PatternFill("solid", fgColor="FFFF00")
            dv.add(ws2.cell(i, j))
    for col, w in zip("ABCDEFGH", (6, 18, 24, 70, 24, 14, 11, 50)):
        ws2.column_dimensions[col].width = w
    tmp = SHEET2.with_name(".tour2.tmp.xlsx")
    wb.save(tmp)
    replace_with_retry(tmp, SHEET2)
    print("feuille créée :", SHEET2)
else:
    print("feuille déjà présente, non modifiée :", SHEET2)
pick2[["clip", "proposition", "p_zone", "switchs_ecran"]].sort_values("clip")
""")

code(r"""
# À relancer une fois le tour 2 rempli : accord proposition / coach et vraie fréquence de la zone
ans2 = pd.read_excel(SHEET2, sheet_name="Clips", dtype={"Clip": str})
ans2 = ans2[ans2["Ta réponse"].notna()]
if ans2.empty:
    print("Tour 2 pas encore rempli.")
else:
    display(pd.crosstab(ans2["Ta réponse"], ans2["Proposition"], margins=True, margins_name="total")
            .rename_axis(index="coach ↓ / proposition →"))
    print(f"accord : {(ans2['Ta réponse'] == ans2['Proposition']).mean():.0%} sur {len(ans2)} clips")
    z = (ans2["Ta réponse"] == "Zone")
    n, k = len(ans2), int(z.sum())
    se = np.sqrt(max(k / n * (1 - k / n), 1e-9) / n)
    print(f"fréquence de la zone (échantillon au hasard) : {k}/{n} = {k / n:.0%} (± {1.96 * se:.0%})")
    forme = ans2.loc[z, "Forme (si zone)"].map(lambda v: f"{v.month}-{v.day}" if hasattr(v, "month") else v)
    print("forme(s) de zone notée(s) :", forme.tolist())
""")

md(r"""
## 7. Ce que le deuxième tour a appris

- **Accord proposition / coach : 85 %** (17/20). Tous les « individuelle » et « individuelle avec switchs » proposés sont confirmés ; **3 des 4 « zone » proposées sont rejetées**.
- **Fréquence de la zone sur 20 clips tirés au hasard : 1/20 ≈ 5 %** (± 10 %) → les 43 % du premier modèle étaient un artefact ; une bonne partie des « zones » du premier tour étaient des **individuelles avec switchs** (cf. les commentaires du coach).
- Conséquence : la dimension défensive **fiable** est **individuelle vs individuelle avec switchs**, où le switch est celui que SkillCorner détecte sur un écran (`pick`, `handoff`, `écran sans ballon`) — confirmé par le coach. La **zone**, trop rare sur 10 matchs (≈ 5 % des attaques placées), n'entre pas dans le tableau final.

## 8. Le tableau croisé final : tactique offensive × défense

- **Attaque** : la dernière action nommée de l'action (pick-and-roll, handoff, isolation, poste bas, écrans sans ballon) ; sinon circulation de balle (≥ 3 passes) ou attaque directe.
- **Défense** : *individuelle avec switchs* si au moins un switch sur écran dans l'action, sinon *individuelle*.
- **Valeur principale** : points **attendus** concédés par action (qualité des tirs + lancers francs, pertes = 0) — peu bruités. Entre parenthèses : points **marqués**.
""")

code(r"""
sw = T.screen_switches()
tabf = pd.DataFrame(index=chances.id).join(off).join(out[["points", "points_attendus", "perte"]]).join(sw)
tabf["tactique_offensive"] = tabf.tactique_offensive.fillna("attaque directe")
tabf["defense"] = np.where(tabf.switchs_ecran.fillna(0) > 0, "individuelle avec switchs", "individuelle")

def cellf(g):
    return pd.Series({"actions": len(g), "pts_attendus": g.points_attendus.mean(), "pts_marques": g.points.mean(),
                      "marge_95": 1.96 * g.points_attendus.std() / np.sqrt(len(g)) if len(g) > 1 else np.nan,
                      "pertes": g.perte.mean()})

final = tabf.groupby(["tactique_offensive", "defense"]).apply(cellf, include_groups=False)
cols = ["individuelle", "individuelle avec switchs"]
rows_ = [r for r in ["pick-and-roll", "écrans sans ballon (passe + écran)", "handoff", "isolation", "poste bas",
                     "circulation de balle", "attaque directe"] if r in final.index.get_level_values(0)]
PA = final.pts_attendus.unstack().reindex(index=rows_, columns=cols)
PM = final.pts_marques.unstack().reindex(index=rows_, columns=cols)
NN = final.actions.unstack().reindex(index=rows_, columns=cols).fillna(0).astype(int)

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
div = LinearSegmentedColormap.from_list("div", ["#b3261e", "#e66767", "#f0efec", "#5598e7", "#104281"])
# bleu = la défense concède PEU (bon pour la défense), rouge = elle concède beaucoup
fig, ax = plt.subplots(figsize=(9.5, 0.75 * len(rows_) + 1.8))
mean_ = tabf.points_attendus.mean()
ax.imshow((-(PA.where(NN >= MIN_N) - mean_)).to_numpy(float), cmap=div, norm=TwoSlopeNorm(0, -0.35, 0.35), aspect="auto")
for i in range(len(rows_)):
    for j in range(len(cols)):
        n = NN.iat[i, j]
        if n == 0:
            continue
        if n >= MIN_N:
            ax.text(j, i, f"{PA.iat[i, j]:.2f}\n({PM.iat[i, j]:.2f} marqués · n={n})", ha="center", va="center",
                    fontsize=9, color=INK)
        else:
            ax.text(j, i, f"trop peu (n={n})", ha="center", va="center", fontsize=9, color=MUTED)
ax.set_xticks(range(len(cols)), ["contre individuelle", "contre individuelle avec switchs"])
ax.set_yticks(range(len(rows_)), rows_)
ax.set_title("Points attendus concédés par action — tactique offensive × défense\n"
             "bleu = la défense concède peu · rouge = elle concède beaucoup · attaques placées, 10 matchs",
             loc="left", fontsize=11, color=INK)
for sp in ax.spines.values():
    sp.set_visible(False)
fig.tight_layout()
save_fig(fig, FIG / "14_attaque_vs_defense.png", dpi=150, bbox_inches="tight")
display(final.round(2))
""")

md(r"""
**Lecture (tendances, 10 matchs)** :
- **Switcher fait baisser la qualité des tirs concédés** face au pick-and-roll, au handoff et à l'isolation — l'écart le plus net est sur le handoff.
- **Exception : les écrans sans ballon**, où switcher concède *plus* : échanger sur un joueur qui coupe semble lui ouvrir un tir.
- La plupart des écarts sont proches de la marge du hasard (colonne `marge_95`) : à présenter comme des **tendances**, que les données supplémentaires des finalistes permettraient de confirmer.
- La **zone** (≈ 5 % des attaques placées d'après le tirage au hasard) est trop rare sur 10 matchs pour sa propre colonne.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                "language_info": {"name": "python"}})
nbf.write(nb, OUT)
print("written", OUT)
