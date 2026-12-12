import nbformat as nbf
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "01_modele_points_attendus.ipynb"
cells = []
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from units import metres  # noqa: E402  (pieds -> pieds + mètres dans le texte)
md = lambda s: cells.append(nbf.v4.new_markdown_cell(metres(s.strip())))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# 01 — Modèle de points attendus en contexte

**But :** estimer la probabilité qu'un tir rentre à partir de **sa position et de la défense autour du tireur au moment du lâcher**.

C'est la brique commune du projet :
- **A — « good shot vs best shot »** : noter aussi les tirs *hypothétiques* des coéquipiers au même instant ;
- **C — défense / closeouts** : mesurer de combien un défenseur fait baisser la valeur du tir ;
- **la carte** : colorer le terrain selon la valeur d'un tir *dans un contexte donné*.

**Contrainte clé : les variables « portables ».** Pour noter un tir qui n'a pas eu lieu (le coéquipier ouvert dans le corner), on ne peut utiliser que ce qui se mesure **sur le tracking à l'instant t** : position, défenseurs, horloge des tirs, profil du tireur. Des variables comme `releaseTime`, `dribblesBefore` ou `complexShotType` n'existent que pour le tir réellement pris. On compare donc :
- un modèle **portable** (utilisable pour A),
- un modèle **complet** (portable + variables d'événement), qui sert juste de plafond de référence.
""")

code(r"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from shotvalue import court as C, data, features, tracking

pd.set_option("display.precision", 3)
M = 0.3048          # 1 ft = 0,3048 m : graphiques et tableaux affichés en mètres (calculs en pieds)
INK, MUTED, BLUE, RED, GRAY = "#2b2a28", "#6b6a66", "#256abf", "#b3261e", "#b4b2ac"
plt.rcParams.update({"figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.edgecolor": GRAY,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False})
""")

md(r"""
## 1. Données : tirs + contexte tracking au lâcher

`frames_for_shots` lit le tracking des 10 matchs aux images du tir (et 5 / 10 images avant, pour les vitesses). Le résultat est mis en cache dans `cache/shot_frames.parquet` (≈ 20 s la première fois, instantané ensuite).

⚠️ **Piège d'orientation** : le tracking n'est pas orienté comme les événements (les équipes changent de côté selon la période). `orientation_signs` retrouve le bon sens par match / période / équipe en attaque.
""")

code(r"""
shots = data.load_shots()
frames = tracking.frames_for_shots(shots)
signs = tracking.orientation_signs(shots, frames)
pos = features.release_positions(shots, frames, signs)      # tous les joueurs autour de chaque tir
feat = features.release_features(pos)

df = shots.merge(feat, left_on="id", right_on="shotId")
skill = data.season_zone_skill()
df = df.merge(skill, left_on=["shooterId", "zone"], right_on=["playerId", "zone"], how="left")
# joueur sans tir de cette zone sur la saison : réussite des tireurs occasionnels, volume nul
df["shooter_zone_fg"] = df.shooter_zone_fg.fillna(df.zone.map(skill.groupby("zone").rare_prior_fg.first()))
df["league_zone_fg"] = df.zone.map(skill.groupby("zone").league_zone_fg.first())
df["shooter_zone_log_att"] = np.log1p(df.zone_attempts.fillna(0))   # volume saison du tireur dans la zone
df["shot_angle"] = np.degrees(np.arctan2(df.y.abs(), df.x - C.HOOP_X))   # 0 = face au panier, 90 = ligne de fond
print(f"{len(shots)} tirs, {len(df)} avec contexte tracking")
""")

md(r"""
### Contrôles de cohérence
Si l'orientation et la jointure sont bonnes, la position du tireur dans le tracking doit coïncider avec `location` des événements, et notre distance au défenseur le plus proche (`d1`) avec `closestDefDist` de SkillCorner.
""")

code(r"""
err = np.hypot(df.x - df.track_x, df.y - df.track_y)
print(f"écart position tracking / événement : médiane {err.median() * M:.2f} m, 99e centile {err.quantile(.99) * M:.2f} m")
print(f"corr(d1, closestDefDist) = {df[['d1', 'closestDefDist']].corr().iloc[0, 1]:.3f}")
print(f"tirs avec les 10 joueurs détectés : {(df.n_detected == 10).mean():.0%}")
""")

md(r"""
## 2. Échantillon de modélisation

- On retire les **tirs manqués sur faute** (ce sont des lancers francs, pas des tirs comptés) et les **tirs désespérés** (> 35 ft).
- Cible : `outcome` (panier réussi). La valeur d'un tir = P(réussite) × 2 ou 3.
""")

code(r"""
m = df[~df.fouled_miss & (df.distance < 35)].copy()
m["made"] = m.outcome.astype(int)
print(f"{len(m)} tirs · réussite {m.made.mean():.1%} · {m.three.mean():.0%} de tirs à 3 pts")
m.groupby("zone").agg(n=("id", "size"), fg=("made", "mean"), d1_med=("d1", "median")).sort_values("n", ascending=False)
""")

md(r"""
## 3. Ce que la défense change — premier regard

Attention aux **effets de confusion** : sous le panier, le défenseur est toujours proche *et* le tir rentre souvent. On regarde donc l'effet de `d1` **séparément** pour les tirs près du cercle et les tirs à 3 pts.
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
groups = {"près du cercle (< 2,4 m)": m.distance < 8, "tirs à 3 pts": m.three}
for label, sel in groups.items():
    g = m[sel]
    b = g.groupby(pd.qcut(g.d1, 5), observed=True).agg(d=("d1", "median"), fg=("made", "mean"), n=("id", "size"))
    axes[0].plot(b.d * M, b.fg, marker="o", lw=2, ms=8, label=label, color=BLUE if "3" in label else RED)
axes[0].set(xlabel="distance du défenseur le plus proche (m)", ylabel="réussite", title="Espace laissé au tireur")
axes[0].legend(frameon=False)

for ax, col, xl, ttl in [(axes[1], "def1_angle", "angle défenseur (0° = entre tireur et panier)", "Position du défenseur"),
                          (axes[2], "def1_closing", "vitesse de fermeture du défenseur (m/s)", "Défenseur qui arrive")]:
    b = m.groupby(pd.qcut(m[col], 5), observed=True).agg(v=(col, "median"), fg=("made", "mean"))
    ax.plot(b.v * (M if col == "def1_closing" else 1), b.fg, marker="o", lw=2, ms=8, color=BLUE)
    ax.set(xlabel=xl, ylabel="réussite", title=ttl)
fig.tight_layout()
""")

md(r"""
## 4. Modèles comparés (validation « un match laissé de côté »)

On entraîne sur 9 matchs, on prédit le 10e, et on tourne. C'est plus honnête qu'un découpage aléatoire : deux tirs du même match partagent les mêmes équipes, arbitres, adresse du jour…

| modèle | variables | rôle |
|---|---|---|
| zone ligue | FG% de la zone sur la saison | plancher naïf |
| SkillCorner `shotQuality` | leur modèle (boîte noire) | la référence à battre ou égaler |
| logistique portable | splines sur distance / défenseur | modèle simple, interprétable |
| boosting portable | idem, arbres + contraintes monotones | candidat principal pour A |
| « élève » de SkillCorner | boosting portable entraîné à **imiter `shotQuality`** | profite de leur modèle, mais reste portable |
| boosting complet | portable + variables d'événement | plafond de référence (non utilisable pour A) |

Métriques (plus bas = mieux, sauf AUC) : **log loss**, **Brier**, **AUC**.
""")

code(r"""
PORTABLE = ["distance", "shot_angle", "three", "d1", "d2", "n_def_6ft", "def1_angle", "def1_closing",
            "shotClock", "shooter_zone_fg", "shooter_zone_log_att"]
EVENT = ["catchAndShoot", "dribblesBefore", "releaseTime", "assistOpp"]
# sens attendu des effets : +1 augmente la réussite, -1 la diminue, 0 libre
MONO = {"distance": -1, "d1": 1, "d2": 1, "def1_closing": -1, "shooter_zone_fg": 1, "shooter_zone_log_att": 1}

X = m[PORTABLE + EVENT].astype(float)
y = m.made.to_numpy()
groups = m.gameId.to_numpy()
cv = LeaveOneGroupOut()

def hgb_clf(cols):
    return HistGradientBoostingClassifier(learning_rate=0.04, max_iter=250, max_depth=3, min_samples_leaf=40,
                                          l2_regularization=1.0, monotonic_cst={c: MONO.get(c, 0) for c in cols},
                                          random_state=0)

spline_cols = ["distance", "d1", "def1_angle", "def1_closing"]
logit = make_pipeline(
    SimpleImputer(strategy="median"),
    ColumnTransformer([("spl", SplineTransformer(n_knots=5, degree=3), [PORTABLE.index(c) for c in spline_cols])],
                      remainder=StandardScaler()),
    LogisticRegression(C=0.5, max_iter=2000))

preds = {
    "zone ligue": m.league_zone_fg.to_numpy(),
    "SkillCorner shotQuality": (m.shotQuality / 100).fillna(m.league_zone_fg).to_numpy(),
    "logistique portable": cross_val_predict(logit, X[PORTABLE], y, groups=groups, cv=cv, method="predict_proba")[:, 1],
    "boosting portable": cross_val_predict(hgb_clf(PORTABLE), X[PORTABLE], y, groups=groups, cv=cv,
                                           method="predict_proba")[:, 1],
    "boosting complet": cross_val_predict(hgb_clf(PORTABLE + EVENT), X, y, groups=groups, cv=cv,
                                          method="predict_proba")[:, 1],
}

# élève : on apprend shotQuality (cible continue, moins bruitée que 0/1) à partir des variables portables
teacher = (m.shotQuality / 100).to_numpy()
student = np.full(len(m), np.nan)
for tr, te in cv.split(X, y, groups):
    tr = tr[~np.isnan(teacher[tr])]
    reg = HistGradientBoostingRegressor(learning_rate=0.04, max_iter=300, max_depth=3, min_samples_leaf=30,
                                        monotonic_cst={c: MONO.get(c, 0) for c in PORTABLE}, random_state=0)
    student[te] = reg.fit(X[PORTABLE].iloc[tr], teacher[tr]).predict(X[PORTABLE].iloc[te])
preds["élève de SkillCorner (portable)"] = student

def scores(p):
    p = np.clip(p, 0.01, 0.99)
    return {"log loss": log_loss(y, p), "Brier": brier_score_loss(y, p), "AUC": roc_auc_score(y, p),
            "moyenne prédite": p.mean()}

res = pd.DataFrame({k: scores(v) for k, v in preds.items()}).T.sort_values("log loss")
print(f"réussite réelle : {y.mean():.3f}")
res
""")

md(r"""
### Calibration
Un bon modèle de points attendus doit être **calibré** : quand il annonce 40 %, ça doit rentrer ~40 % du temps. C'est indispensable pour comparer des options entre elles dans A.
""")

code(r"""
fig, ax = plt.subplots(figsize=(6, 5.5))
show = {"SkillCorner shotQuality": GRAY, "boosting portable": BLUE, "élève de SkillCorner (portable)": RED}
for name, col in show.items():
    p = preds[name]
    b = pd.DataFrame({"p": p, "y": y}).groupby(pd.qcut(p, 8, duplicates="drop"), observed=True).mean()
    ax.plot(b.p, b.y, marker="o", ms=8, lw=2, color=col, label=name)
ax.plot([0, 1], [0, 1], ls="--", color=GRAY, lw=1)
ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="probabilité prédite", ylabel="réussite observée", title="Calibration (hors échantillon)")
ax.legend(frameon=False, fontsize=9)
""")

md(r"""
## 4 bis. Les lancers francs

Un tir ne rapporte pas que son panier : il peut **provoquer une faute**. Fauché sur un tir manqué → 2 ou 3 lancers francs ; fauché sur un panier marqué → 1 lancer franc en plus (*and-one*). Les points de ces lancers francs sont attribués à la **position du tir** sur lequel la faute a été commise (SkillCorner relie chaque lancer franc à son tir via `shotId`) ; les lancers francs hors tir (pénalité, technique) ne dépendent pas d'une position de tir et ne sont pas comptés.

Valeur d'un tir, lancers francs compris :

$$\text{xPts} = (1-p_f)\cdot \text{xFG}\cdot v \;+\; p_f\cdot\big[m\,(v+\text{LF}) + (1-m)\,v\cdot\text{LF}\big]$$

- $p_f$ = probabilité d'être fauché, d'après la distance et la défense (modèle ci-dessous) ;
- $m$ = part des tirs fauchés qui rentrent quand même ; LF = réussite de la ligue aux lancers francs ; $v$ = 2 ou 3.
""")

code(r"""
from shotvalue import model as xm

f_df = df[df.distance < 35].copy()                 # tous les tirs, y compris manqués sur faute
f_df["three"] = f_df.three.astype(float)
yf = f_df.fouled.astype(int).to_numpy()
Xf = f_df[xm.FOUL_FEATURES].astype(float)
pf_cv = cross_val_predict(xm.foul_pipeline(), Xf, yf, groups=f_df.gameId, cv=cv, method="predict_proba")[:, 1]
zone_rate = f_df.groupby("zone").fouled.transform("mean").clip(0.005, 0.995)   # repère généreux (vu sur tout)
display(pd.DataFrame({
    "taux par zone (repère)": {"log loss": log_loss(yf, zone_rate), "AUC": roc_auc_score(yf, zone_rate)},
    "modèle position + défense (match laissé de côté)": {"log loss": log_loss(yf, pf_cv), "AUC": roc_auc_score(yf, pf_cv)},
}).T)

FT_PCT = float(data.load_table("free_throws").outcome.mean())
MAKE_FOULED = float(f_df[f_df.fouled].outcome.mean())
print(f"réussite aux lancers francs {FT_PCT:.1%} · tirs fauchés qui rentrent quand même {MAKE_FOULED:.1%} · "
      f"tirs fauchés {yf.mean():.1%}")

foul_model = xm.foul_pipeline().fit(Xf, yf)
FOUL_PATH = Path.cwd().parent / "models" / "foul.joblib"
FOUL_PATH.parent.mkdir(exist_ok=True)
xm.save_foul(FOUL_PATH, foul_model, Xf, FT_PCT, MAKE_FOULED)
foul = xm.load(FOUL_PATH)

f_df["pf"] = pf_cv
(f_df.groupby("zone").agg(tirs=("id", "size"), fautes_reelles=("fouled", "mean"), fautes_predites=("pf", "mean"))
     .sort_values("fautes_reelles", ascending=False))
""")

md(r"""
## 5. La carte contextuelle — ta heat map, version « en contexte »

**Quel modèle ?** On retient l'**« élève » de SkillCorner** (boosting entraîné à reproduire `shotQuality` à partir des variables portables). Son log loss est quasi identique au boosting entraîné sur 0/1, mais il est bien plus **stable** : avec seulement ~500 tirs à 3 pts, le boosting « 0/1 » colle au bruit et, appliqué à des positions hypothétiques (notebook 02), il inventait des tirs à 3 pts réussis à 68 %. La cible `shotQuality` est continue et lisse, l'élève hérite de cette régularité. En plus, les variables sont **bornées** à la plage vue à l'entraînement (1er–99e centile) avant chaque prédiction.

On entraîne ce modèle sur **tous** les tirs, puis on le fait tourner sur une grille du terrain en **fixant le contexte défensif**. Même terrain, trois situations : défenseur collé, à distance moyenne, en retard.

Valeur affichée = **points attendus par tir, lancers francs compris** (formule de la section 4 bis).
""")

code(r"""
from shotvalue import model as xm

MODEL_NAME = "élève de SkillCorner (portable)"
has_sq = m.shotQuality.notna().to_numpy()
lo, hi = X[PORTABLE].quantile(0.01), X[PORTABLE].quantile(0.99)
final = HistGradientBoostingRegressor(learning_rate=0.04, max_iter=300, max_depth=3, min_samples_leaf=30,
                                      monotonic_cst={c: MONO.get(c, 0) for c in PORTABLE}, random_state=0)
final.fit(X[PORTABLE][has_sq].clip(lo, hi, axis=1), teacher[has_sq])
MODEL_PATH = Path.cwd().parent / "models" / "xfg_portable.joblib"
MODEL_PATH.parent.mkdir(exist_ok=True)
xm.save(MODEL_PATH, final, PORTABLE, X[has_sq], MODEL_NAME)
bundle = xm.load(MODEL_PATH)

zone_fg = skill.groupby("zone").league_zone_fg.first()
zone_vol = m.groupby("zone").shooter_zone_log_att.median()            # volume typique des tireurs de la zone
gu, gv = np.meshgrid(np.arange(-C.HALF_WID + 0.5, C.HALF_WID, 0.5), np.arange(0.5, C.HALF_LEN - 12, 0.5))
gx, gy = gv.ravel() - C.HALF_LEN, -gu.ravel()                 # retour au repère SkillCorner
three = C.is_three(gu.ravel(), gv.ravel())

def grid_xpts(d1, angle=20, closing=0.0, shot_clock=12.0):
    G = pd.DataFrame({
        "distance": np.hypot(gx - C.HOOP_X, gy), "shot_angle": np.degrees(np.arctan2(np.abs(gy), gx - C.HOOP_X)),
        "three": three.astype(float), "d1": d1, "d2": d1 + 5, "n_def_6ft": float(d1 <= 6) + (d1 + 5 <= 6),
        "def1_angle": angle, "def1_closing": closing, "shotClock": shot_clock,
        "shooter_zone_fg": zone_fg.reindex(C.zone_of(gu.ravel(), gv.ravel())).to_numpy(),
        "shooter_zone_log_att": zone_vol.reindex(C.zone_of(gu.ravel(), gv.ravel())).to_numpy()})
    xp = xm.predict_xpts(bundle, G, foul)          # lancers francs compris (section 4 bis)
    xp[G.distance > 28] = np.nan                                  # quasi aucun tir au-delà : on ne montre pas d'extrapolation
    return xp.reshape(gu.shape)

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
div = LinearSegmentedColormap.from_list("div", ["#b3261e", "#e66767", "#f0efec", "#5598e7", "#104281"])
norm = TwoSlopeNorm(vcenter=1.08, vmin=0.5, vmax=1.66)

situations = [(2, "Défenseur collé (0,6 m)"), (4, "Défenseur à 1,2 m"), (8, "Défenseur en retard (2,4 m)")]
fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), layout="constrained")
for ax, (d1, title) in zip(axes, situations):
    im = ax.pcolormesh(gu, gv, grid_xpts(d1), cmap=div, norm=norm, shading="auto", rasterized=True)
    C.draw_half_court(ax)
    ax.set_title(title, color=INK, loc="left", fontsize=12, fontweight="semibold")
fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, label="points attendus par tir")
fig.suptitle("Valeur d'un tir selon la position et l'espace laissé par le défenseur — lancers francs compris (tireur moyen)",
             color=INK, x=0.01, ha="left", fontsize=13)
""")

md(r"""
### Lecture des effets du modèle
Comment la probabilité de réussite évolue quand on fait varier **une** variable, les autres restant à leur valeur habituelle (dépendance partielle).
""")

code(r"""
from sklearn.inspection import PartialDependenceDisplay
fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
PartialDependenceDisplay.from_estimator(final, X[PORTABLE].clip(lo, hi, axis=1), ["d1", "def1_angle", "def1_closing", "shooter_zone_fg"],
                                        ax=axes, line_kw={"color": BLUE, "lw": 2})
fig.tight_layout()
""")

code(r"""
print("modèle sauvegardé :", MODEL_PATH, "·", bundle["name"])
""")


md(r"""
## 5 bis. Qui tire ? Ajustement selon le tireur

**L'idée (Kevin)** : un défenseur peut laisser un mauvais shooteur ouvert exprès. Un tir « ouvert » ne vaut donc pas la même chose pour tout le monde.

**Le problème** : notre élève imite `shotQuality`, qui ne dépend presque pas du tireur. Pour le même tir, un shooteur à 30 % et un à 40 % sur la saison reçoivent la même probabilité.

**La correction** (échelle logit, un seul paramètre β appris sur les vrais paniers) :
$$\text{logit}(p') = \text{logit}(p) + \beta\,\big[\text{logit}(\text{réussite saison du tireur dans la zone}) - \text{logit}(\text{réussite de la ligue dans la zone})\big]$$

⚠️ **Fuite évitée** : la réussite saison est calculée **sans nos 10 matchs** (`data.season_zone_skill` les retire). Avec la fuite, β montait à 2,1 et le gain paraissait 10 fois plus grand : un tireur qui rate dans nos matchs semblait « mauvais » *parce qu'il* avait raté.
""")

code(r"""
from shotvalue import pipeline

ev = pipeline.evaluate_xfg(m)        # match laissé de côté, β réappris dans chaque pli
display(pd.DataFrame({
    "SkillCorner shotQuality": {"sans le tireur": ev["log_loss_skillcorner"], "avec le tireur": ev["log_loss_skillcorner_shooter"]},
    "élève (portable)": {"sans le tireur": ev["log_loss_student"], "avec le tireur": ev["log_loss_student_shooter"]},
}).T.style.format("{:.4f}").set_caption("log loss (plus bas = mieux)"))

league = m.groupby("zone").league_zone_fg.first().to_dict()
delta = xm.shooter_delta(m, league)
base = {**xm.load(MODEL_PATH), "skill_beta": None}            # modèle sans ajustement
beta = xm.fit_skill_beta(xm.predict_xfg(base, m), m.made, delta)
has = m.shotQuality.notna().to_numpy()
beta_sk = xm.fit_skill_beta(m.shotQuality[has] / 100, m.made[has], delta[has])
bundle = xm.set_skill_adjustment(MODEL_PATH, league, beta, beta_sk)
print(f"β = {beta:.2f} (notre modèle) · {beta_sk:.2f} (SkillCorner) — 1 voudrait dire « on croit totalement la réussite saison »")

# même tir à 3 pts ouvert, trois tireurs différents
ex = m[m.three.astype(bool) & (m.d1 > 6)].iloc[[0]].copy()
for fg in (0.30, 0.35, 0.40):
    ex["shooter_zone_fg"] = fg
    print(f"tireur à {fg:.0%} sur la saison dans la zone → {xm.predict_xfg(base, ex)[0]:.1%} avant, "
          f"{xm.predict_xfg(bundle, ex)[0]:.1%} après l'ajustement")
""")

code(r"""
th = m[m.three.astype(bool)].copy()
th["xfg_avant"], th["xfg_apres"] = xm.predict_xfg(base, th), xm.predict_xfg(bundle, th)
th["tireur"] = pd.qcut(th.shooter_zone_fg.rank(method="first"), 3, labels=["faible", "moyen", "bon"])
show = lambda d: d.groupby("tireur", observed=True).agg(tirs=("id", "size"), réussite_saison=("shooter_zone_fg", "mean"),
                                                        réussite_réelle=("made", "mean"), modèle_avant=("xfg_avant", "mean"),
                                                        modèle_après=("xfg_apres", "mean"))
display(show(th).style.format({"réussite_saison": "{:.1%}", "réussite_réelle": "{:.1%}", "modèle_avant": "{:.1%}",
                               "modèle_après": "{:.1%}"}).set_caption("Tous les tirs à 3 pts"))
display(show(th[th.d1 > 6]).style.format({"réussite_saison": "{:.1%}", "réussite_réelle": "{:.1%}", "modèle_avant": "{:.1%}",
                                          "modèle_après": "{:.1%}"}).set_caption("Tirs à 3 pts ouverts (défenseur > 1,8 m)"))
""")

md(r"""
**Lecture** : le gain de log loss est **petit mais réel** (validé match par match). Surtout, le modèle fait maintenant ce qu'un coach attend : **le tir ouvert d'un mauvais shooteur perd de la valeur**, et une passe vers un bon shooteur en gagne. Sur 10 matchs, la réussite réelle par groupe reste très bruitée (≈ 170 tirs par groupe) : c'est pour ça qu'on s'appuie sur la saison entière (317 autres matchs), pas sur ces 10 matchs.
""")

md(r"""
## 6. À toi de jouer — pistes d'expérimentation

1. **Contexte de la carte** : dans `grid_xpts`, change `angle` (0 = défenseur devant, 120 = défenseur derrière), `closing` (un défenseur qui arrive à 8 ft/s) ou `shot_clock` (2 s restantes).
2. **Profil de tireur** : remplace `shooter_zone_fg` / `shooter_zone_log_att` par le FG% et le volume d'un joueur précis pour voir *sa* carte (voir `data.season_zone_skill()`).
3. **Nouvelles variables** : deuxième défenseur en aide (`d2`), vitesse du tireur (`shooter_speed`), nombre de joueurs détectés (qualité du tracking)… ajoute-les à `PORTABLE` et regarde si le log loss baisse.
4. **Robustesse** : refais le tableau en ne gardant que les tirs où `n_detected == 10`.

**Limites connues** : la carte peut garder des « marches » (le modèle est fait d'arbres) ; 10 matchs seulement ; `shooter_zone_fg` vient des agrégats saison, dont on retire nos 10 matchs (sinon fuite d'information, voir 5 bis) ; la vitesse de fermeture est calculée sur 0,4 s.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                "language_info": {"name": "python"}})
OUT.parent.mkdir(exist_ok=True)
nbf.write(nb, OUT)
print("written", OUT)
