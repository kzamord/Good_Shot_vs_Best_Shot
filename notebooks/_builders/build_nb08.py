import nbformat as nbf
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "08_risque_de_perte_de_balle.ipynb"
cells = []
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from units import metres  # noqa: E402  (pieds -> pieds + mètres dans le texte)
md = lambda s: cells.append(nbf.v4.new_markdown_cell(metres(s.strip())))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 08 — Le risque de perte de balle sur une passe

Jusqu'ici, une option de passe était **exclue** dès qu'un défenseur se trouvait à moins de 2 ft de la ligne de passe, et considérée **sans risque** sinon. Trop binaire.

On apprend ici une **probabilité d'interception** sur les vraies passes des 10 matchs, puis chaque option de passe vaut :

$$\text{valeur} = (1 - p_{\text{perte}}) \times \text{xPts(option)}$$

(une perte = 0 point pour l'attaque ; on ne compte pas, prudemment, la contre-attaque adverse qui suit).

**Échantillon** : passes en zone avant, hors remises en jeu. **Difficulté** : pour une passe interceptée, SkillCorner ne dit pas à qui elle était destinée → le **receveur visé** est le coéquipier le mieux aligné avec la direction passeur → point d'interception (position du ballon au moment de l'interception).
""")

code(r"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

from shotvalue.io import save_fig
from shotvalue import data, tracking, turnovers as TO

pd.set_option("display.precision", 3)
M = 0.3048          # 1 ft = 0,3048 m : graphiques et tableaux affichés en mètres (calculs en pieds)
INK, MUTED, GRAY, SURF, BLUE, RED = "#2b2a28", "#6b6a66", "#b4b2ac", "#fcfcfb", "#2a78d6", "#e34948"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRAY,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
FIG = Path.cwd().parent / "figures"

shots = data.load_shots()
signs = tracking.orientation_signs(shots, tracking.frames_for_shots(shots))
p = TO.pass_moments()
rows, _ = TO.pass_features(p, signs, data.season_zone_skill())
print(f"{len(p)} passes en zone avant (hors remises en jeu), dont {int(p.turnover.sum())} perdues · "
      f"receveur (visé) retrouvé pour {len(rows)} passes, dont {int(rows.turnover.sum())} perdues")
""")

md(r"""
## 1. Ce qui distingue une passe perdue

| variable | définition |
|---|---|
| `lane_min_def` | distance (ft) du défenseur le plus proche de la ligne de passe (hors 4 ft à chaque bout) |
| `lane_n4` | nombre de défenseurs à moins de 4 ft de la ligne |
| `pass_dist` | longueur de la passe (ft) |
| `d1_receveur` | distance du défenseur le plus proche du receveur |
| `pression_passeur` | distance du défenseur le plus proche du passeur |
""")

code(r"""
rows.groupby("turnover")[TO.RISK_FEATURES].median().rename(index={False: "passe réussie", True: "passe perdue"})
""")

md("## 2. Le modèle contre l'ancienne règle (match laissé de côté)")

code(r"""
X = rows[TO.RISK_FEATURES].astype(float).fillna(rows[TO.RISK_FEATURES].median())
y = rows.turnover.astype(int).to_numpy()
pr = cross_val_predict(TO.risk_pipeline(), X.to_numpy(), y, groups=rows.gameId, cv=LeaveOneGroupOut(),
                       method="predict_proba")[:, 1]
rule = (rows.lane_min_def < 2).astype(int).to_numpy()
pd.DataFrame({
    "règle « défenseur à < 0,6 m de la ligne »": {"AUC": roc_auc_score(y, rule),
                                                 "passes exclues": rule.mean(), "pertes attrapées": rule[y == 1].mean()},
    "modèle de risque": {"AUC": roc_auc_score(y, pr), "log loss": log_loss(y, pr),
                         "log loss sans modèle": log_loss(y, np.full(len(y), y.mean()))},
}).T
""")

code(r"""
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.6))
b = pd.DataFrame({"p": pr, "y": y}).groupby(pd.qcut(pr, 6, duplicates="drop"), observed=True).mean()
a1.plot(b.p, b.y, marker="o", ms=8, lw=2, color=BLUE)
a1.plot([0, b.p.max() * 1.1], [0, b.p.max() * 1.1], ls="--", color=GRAY, lw=1)
a1.set(xlabel="risque prédit", ylabel="taux de perte observé", title="Calibration (match laissé de côté)")

final = TO.risk_pipeline().fit(X.to_numpy(), y)
typ = X.median()
lanes = np.linspace(0, 10, 101)
for dist, col in [(12, BLUE), (20, GRAY), (30, RED)]:
    G = pd.DataFrame([typ] * len(lanes))
    G["lane_min_def"], G["pass_dist"], G["lane_n4"] = lanes, dist, np.where(lanes < 4, 1, 0)
    a2.plot(lanes * M, final.predict_proba(G[TO.RISK_FEATURES].to_numpy())[:, 1], lw=2, color=col, label=f"passe de {dist * M:.1f} m")
a2.axvline(2 * M, color=INK, ls=":", lw=1)
a2.text(2.1 * M, a2.get_ylim()[1] * 0.9, "ancienne règle : exclue en dessous", fontsize=8.5, color=MUTED)
a2.set(xlabel="distance du défenseur le plus proche de la ligne de passe (m)", ylabel="risque de perte",
       title="Le risque monte quand un défenseur coupe la ligne (saut à 1,2 m : il compte « dans la ligne »)")
a2.legend(frameon=False)
fig.tight_layout()
save_fig(fig, FIG / "15_risque_de_perte.png", dpi=150, bbox_inches="tight")
""")

code(r"""
MODEL = Path.cwd().parent / "models" / "turnover.joblib"
joblib.dump({"model": final, "features": TO.RISK_FEATURES, "n_passes": len(rows), "n_pertes": int(y.sum())}, MODEL)
print("modèle sauvegardé :", MODEL)
""")

md(r"""
## 3. Limites
- **73 pertes** seulement : un petit modèle à 5 variables, pas plus.
- Le **receveur visé** d'une passe interceptée est déduit de la géométrie, pas observé.
- Le modèle apprend sur les passes **réellement tentées** (les joueurs évitent les passes très risquées) : pour une passe hypothétique très dangereuse, le risque est probablement **sous-estimé**.
- Après une perte de balle, l'adversaire part souvent en contre-attaque : non compté ici (choix prudent).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                "language_info": {"name": "python"}})
nbf.write(nb, OUT)
print("written", OUT)
