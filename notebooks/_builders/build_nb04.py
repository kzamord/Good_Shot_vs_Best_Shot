import nbformat as nbf
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "04_la_defense_dans_l_equation.ipynb"
cells = []
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from units import metres  # noqa: E402  (pieds -> pieds + mètres dans le texte)
md = lambda s: cells.append(nbf.v4.new_markdown_cell(metres(s.strip())))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 04 — La défense dans l'équation : où sera la défense quand le ballon arrivera ?

**Pourquoi.** Une option de passe ne vaut que ce que la défense lui laisse *au moment où le receveur peut tirer*. Le notebook 02 supposait que seul le défenseur le plus proche revient, à une vitesse fixe (7 ft/s). Ici on remplace cette hypothèse par un **modèle cinématique** et, surtout, on **le vérifie sur des faits**.

**Le modèle** (inspiré des modèles de « temps d'arrivée » : Spearman 2017, et Blom 2026 sur ces mêmes données ACB) :
1. chaque défenseur garde son élan pendant un **temps de réaction** ;
2. puis le défenseur qui peut arriver **en premier** court droit sur le receveur à **vitesse max**, et s'arrête à une **distance plancher** (un closeout ne traverse pas le tireur) ;
3. le receveur, lui aussi, continue sur sa lancée pendant le vol du ballon.

**Le banc d'essai.** Les **vraies passes suivies d'un catch-and-shoot du receveur** (≤ 3 s). Au moment de la passe, on prédit la distance du défenseur au moment du tir… et on la compare à la distance réelle mesurée par SkillCorner (`closestDefDist`). Les paramètres sont choisis **match par match en laissant le match testé de côté**.
""")

code(r"""
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from shotvalue import arrival, court as C, data, features, model as xm, options, tracking

pd.set_option("display.precision", 3)
M = 0.3048          # 1 ft = 0,3048 m : graphiques et tableaux affichés en mètres (calculs en pieds)
INK, MUTED, GRAY, SURF = "#2b2a28", "#6b6a66", "#b4b2ac", "#fcfcfb"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRAY,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
PASS_SPEED, CATCH_TIME = 51.3, 0.8          # calibrés au notebook 02
""")

md("## 1. L'échantillon : passe → catch-and-shoot")

code(r"""
shots = data.load_shots()
signs = tracking.orientation_signs(shots, tracking.frames_for_shots(shots))
skill = data.season_zone_skill()

p = data.load_table("passes")
p = p[(p.complete == True) & (p.ledToShot == True)]
m = p.merge(shots[["id", "chanceId", "shooterId", "startFrame", "shotQuality", "closestDefDist", "catchAndShoot",
                   "value", "outcome"]].rename(columns={"id": "shotId", "startFrame": "shotFrame"}),
            left_on=["chanceId", "receiverId"], right_on=["chanceId", "shooterId"])
m = m[m.shotFrame > m.endFrame].sort_values("shotFrame").groupby("id").head(1)
m["delai_tir"] = (m.shotFrame - m.startFrame) / tracking.FPS
m = m[m.catchAndShoot & (m.delai_tir <= 3) & m.shotQuality.notna() & m.closestDefDist.notna()].reset_index(drop=True)

# chaque passe est traitée comme un « instant de décision » du passeur
pseudo = m[["id", "gameId", "startFrame", "period", "offTeamId", "defTeamId", "passerId", "shotClock"]].rename(
    columns={"passerId": "shooterId"})
frames = tracking.frames_for(pseudo, "startFrame", lags=(0, 5, 10), name="pass_frames3")
pos = features.release_positions(pseudo, frames, signs)
print(f"{len(m)} passes suivies d'un catch-and-shoot · délai passe→tir médian {m.delai_tir.median():.1f} s")
""")

md(r"""
## 2. Calibrer le modèle (sans tricher)

Pour chaque passe : positions et vitesses des 5 défenseurs et du receveur au moment de la passe, temps prévu = vol du ballon + réception/tir. On teste une grille de paramètres et, pour chaque match, on choisit les paramètres **sur les 9 autres matchs**.
""")

code(r"""
kin = lambda role: options._player_kinematics(pos, lambda q: q.role == role)
defs, offs = kin("def"), kin("off")
rec = m[["id", "receiverId", "distance", "closestDefDist", "gameId"]].merge(
    offs, left_on=["id", "receiverId"], right_on=["shotId", "playerId"])
defs["k"] = defs.groupby("shotId").cumcount()
defs = defs[defs.k < 5]
row = {s: i for i, s in enumerate(rec.id)}
D, Dv = np.full((len(rec), 5, 2), np.nan), np.zeros((len(rec), 5, 2))
d = defs[defs.shotId.isin(row)]
ri = d.shotId.map(row).to_numpy()
D[ri, d.k, 0], D[ri, d.k, 1], Dv[ri, d.k, 0], Dv[ri, d.k, 1] = d.x, d.y, d.vx, d.vy

flight = rec.distance.to_numpy() / PASS_SPEED
T = flight + CATCH_TIME
truth = rec.closestDefDist.to_numpy()
games = rec.gameId.to_numpy()

def predict(reaction, vmax, floor, lead, idx=slice(None)):
    tgt = rec[["x", "y"]].to_numpy()[idx] + rec[["vx", "vy"]].to_numpy()[idx] * (flight[idx] * lead)[:, None]
    return arrival.predict_close_distances(D[idx], Dv[idx], tgt, T[idx], reaction, vmax, floor).min(1)

GRID = list(product([0.1, 0.3, 0.5, 0.7], [7, 9, 11, 13, 15], [3, 4, 5], [0.0, 0.5, 1.0]))
mae = lambda a, b: np.nanmean(np.abs(a - b))
logo = np.full(len(rec), np.nan)
chosen = []
for g in np.unique(games):
    tr, te = games != g, games == g
    best = min(GRID, key=lambda q: mae(predict(*q, idx=tr), truth[tr]))
    chosen.append(best)
    logo[te] = predict(*best, idx=te)
in_sample = min(GRID, key=lambda q: mae(predict(*q), truth))
r_, v_, f_, l_ = in_sample
print(f"paramètres retenus (tous matchs) : réaction {r_:.1f} s · vmax {v_} ft/s ({v_ * M:.1f} m/s) · "
      f"plancher {f_} ft ({f_ * M:.1f} m) · avance receveur ×{l_}")
print("paramètres choisis par match :", pd.Series(chosen).value_counts().head(3).to_dict())
""")

md("## 3. Prédire la distance du défenseur au moment du tir")

code(r"""
static = np.linalg.norm(rec[["x", "y"]].to_numpy()[:, None, :] - D, axis=2)
static = np.nanmin(static, axis=1)
old = np.maximum(static - 7.0 * T, np.minimum(static, 3.6))       # hypothèse du notebook 02

def bilan(pred):
    ok = ~np.isnan(pred)
    return {"erreur moyenne (m)": mae(pred, truth) * M, "corrélation": np.corrcoef(pred[ok], truth[ok])[0, 1],
            "biais (prédit − réel, m)": np.nanmean(pred - truth) * M}

table = pd.DataFrame({"défense immobile": bilan(static), "notebook 02 (2,1 m/s, plus proche seul)": bilan(old),
                      "cinématique (match laissé de côté)": bilan(logo)}).T
table
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, (name, pred, col) in zip(axes, [("notebook 02", old, CAT[1]), ("cinématique", logo, CAT[0])]):
    ax.scatter(truth * M, pred * M, s=14, alpha=0.45, color=col, edgecolor="none")
    b = pd.DataFrame({"t": truth * M, "p": pred * M}).groupby(pd.qcut(truth, 8), observed=True).mean()
    ax.plot(b.t, b.p, color=INK, lw=2, marker="o", ms=7, label="moyenne par tranche")
    ax.plot([0, 4.3], [0, 4.3], ls="--", color=GRAY, lw=1)
    ax.set(xlim=(0, 4.3), ylim=(0, 4.3), xlabel="distance réelle du défenseur au tir (m)",
           ylabel="distance prédite au moment de la passe (m)", title=f"{name} — corr {bilan(pred)['corrélation']:.2f}")
    ax.legend(frameon=False)
fig.tight_layout()
""")

md(r"""
## 4. Le test qui compte : la valeur de l'option

On évalue l'option du receveur **au moment de la passe** avec chaque méthode (même modèle de tir que les notebooks 01-02), puis on compare à la qualité du tir qu'il a **réellement obtenu** (`shotQuality` SkillCorner).
""")

code(r"""
c0 = options.candidate_features(pos, skill, pseudo[["id", "shotClock"]].rename(columns={"id": "shotId"}))
bundle = xm.load(Path.cwd().parent / "models" / "xfg_portable.joblib")
ends = {"notebook 02": options.apply_pass_delay(c0, PASS_SPEED, CATCH_TIME, 6.96, 3.62),
        "cinématique": options.apply_kinematic(c0, pos, skill, PASS_SPEED, CATCH_TIME)}
res = {}
for name, c in ends.items():
    c["xfg"] = xm.predict_xfg(bundle, c)
    r = c.merge(m[["id", "receiverId", "shotQuality", "outcome"]], left_on=["shotId", "playerId"],
                right_on=["id", "receiverId"])
    res[name] = r
pd.DataFrame({k: {"corrélation avec shotQuality": np.corrcoef(r.xfg, r.shotQuality)[0, 1],
                  "xFG prédit moyen": r.xfg.mean(), "shotQuality réel moyen": r.shotQuality.mean() / 100,
                  "réussite réelle": r.outcome.mean()} for k, r in res.items()}).T
""")

code(r"""
fig, ax = plt.subplots(figsize=(6.5, 5.5))
for (name, r), col in zip(res.items(), [CAT[1], CAT[0]]):
    b = r.groupby(pd.qcut(r.xfg, 6, duplicates="drop"), observed=True).agg(p=("xfg", "mean"), q=("shotQuality", "mean"))
    ax.plot(b.p, b.q / 100, marker="o", ms=8, lw=2, color=col, label=name)
ax.plot([0.2, 0.7], [0.2, 0.7], ls="--", color=GRAY, lw=1)
ax.set(xlabel="valeur d'option prédite au moment de la passe (xFG)", ylabel="qualité du tir réellement obtenu (shotQuality)",
       title="Les options prédites tiennent-elles leurs promesses ?")
ax.legend(frameon=False)
""")

md(r"""
## 5. Un exemple, pour voir le modèle à l'œuvre
Positions **au moment de la passe** (pleins), position **prédite** du défenseur qui ferme (flèche), et positions **réelles au moment du tir** (cercles vides).
""")

code(r"""
# une passe où le défenseur a beaucoup fermé (immobile -> faux), avec une erreur de prédiction typique
err = np.abs(logo - truth)
cand_i = np.where((static - truth > 3) & ~np.isnan(err))[0]
i = cand_i[np.argsort(err[cand_i])[len(cand_i) // 2]]
pid, mm = rec.id.iloc[i], m.set_index("id").loc[rec.id.iloc[i]]
reaction, vmax, floor, lead = in_sample
tgt = rec[["x", "y"]].to_numpy()[i:i + 1] + rec[["vx", "vy"]].to_numpy()[i:i + 1] * flight[i] * lead
P, closer, _ = arrival.project_positions(D[i:i + 1].copy(), Dv[i:i + 1], tgt, T[i:i + 1], reaction, vmax, floor)
k = closer[0]

now = pos[(pos.shotId == pid) & (pos.lag == 0)]
sh_frames = tracking.frames_for_shots(shots)
rel = sh_frames[(sh_frames.gameId == mm.gameId) & (sh_frames.frameIdx == mm.shotFrame)].copy()
sg = signs[(signs.gameId == mm.gameId) & (signs.period == mm.period) & (signs.offTeamId == mm.offTeamId)].sign
rel["x"], rel["y"] = rel.x * int(sg.iloc[0]), rel.y * int(sg.iloc[0])
relp = rel[rel.playerId != -1].merge(now[["playerId", "role"]], on="playerId")

fig, ax = plt.subplots(figsize=(7, 7))
C.draw_fiba(ax)
for frame_df, filled in [(now, True), (relp, False)]:
    for role, col in [("def", "#e34948"), ("off", "#2a78d6"), ("shooter", "#2a78d6")]:
        q = frame_df[frame_df.role == role]
        if filled:
            ax.scatter(q.y, q.x, s=200, color=col, edgecolor="white", zorder=4)
        else:
            ax.scatter(q.y, q.x, s=200, facecolor="none", edgecolor=col, lw=2, zorder=3)
r0 = now[now.playerId == mm.receiverId]
ax.scatter(r0.y, r0.x, s=480, facecolor="none", edgecolor=INK, lw=2, zorder=5)
ax.annotate("", xy=(P[0, k, 1], P[0, k, 0]), xytext=(D[i, k, 1], D[i, k, 0]),
            arrowprops=dict(arrowstyle="-|>", color=INK, lw=2), zorder=6)
ax.scatter([P[0, k, 1]], [P[0, k, 0]], marker="x", s=120, color=INK, zorder=7)
ax.set_title(f"Défenseur prédit à {logo[i] * M:.1f} m du receveur (entouré), réel {truth[i] * M:.1f} m\n"
             "plein = au moment de la passe · vide = au moment du tir · × = position prédite du closeout",
             loc="left", fontsize=10, color=INK)
""")


md(r"""
## 6. Conclusion

- Le modèle cinématique **prédit mieux** où sera le défenseur que l'hypothèse du notebook 02, et la valeur d'option qu'il produit est **nettement plus liée** à la qualité du tir réellement obtenu.
- Les paramètres calibrés sont réalistes et rejoignent ceux trouvés indépendamment par d'autres travaux sur ces données (≈ 10 ft/s de course de closeout).
- **Décision** : le notebook 02 utilise désormais `options.apply_kinematic` (paramètres dans `arrival.PARAMS`).

**Limites** : 555 passes, 10 matchs ; un seul défenseur ferme (pas de double rotation) ; la passe est supposée réussie (risque d'interception géré à part par la ligne de passe).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                "language_info": {"name": "python"}})
nbf.write(nb, OUT)
print("written", OUT)
