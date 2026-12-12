"""Save / load / predict for the portable expected-FG model.

The bundle stores the feature list and the 1st-99th percentile range seen in
training: features are clipped to it before predicting, so hypothetical shots
(a teammate's option) never push the model into territory it has not seen.
"""
import joblib
import numpy as np


def save(path, model, features, X_train, name):
    joblib.dump({"model": model, "features": list(features), "name": name,
                 "lo": X_train[features].quantile(0.01), "hi": X_train[features].quantile(0.99)}, path)


def load(path):
    return joblib.load(path)


def predict_xfg(bundle, X):
    Xc = X[bundle["features"]].astype(float).clip(bundle["lo"], bundle["hi"], axis=1)
    m = bundle["model"]
    p = m.predict_proba(Xc)[:, 1] if hasattr(m, "predict_proba") else m.predict(Xc)
    return skill_adjust(bundle, np.clip(p, 0.01, 0.99), X)


# --- who is shooting -------------------------------------------------------------
# The portable model imitates SkillCorner's shotQuality, which barely depends on the
# shooter: an open three is worth the same for a 30 % and a 40 % shooter. We add the
# shooter on the logit scale:
#     logit(p') = logit(p) + beta * [logit(shooter season FG% in the zone) - logit(league FG% in the zone)]
# beta is fitted on actual makes (one parameter, season skill computed WITHOUT the
# tracked games, see data.season_zone_skill). beta = 1 would trust the season % fully.
def _logit(p):
    p = np.clip(np.asarray(p, float), 0.01, 0.99)
    return np.log(p / (1 - p))


def shooter_delta(X, league_zone_fg):
    """Logit gap between the shooter and the league in the shot's zone (0 if unknown)."""
    if "shooter_zone_fg" not in X:
        return None
    if "zone" in X:
        league = X["zone"].map(league_zone_fg)
    elif "league_zone_fg" in X:
        league = X["league_zone_fg"]
    else:
        return None
    shooter = X["shooter_zone_fg"].astype(float)
    league = league.astype(float).fillna(shooter)
    return _logit(shooter.fillna(league)) - _logit(league)


def skill_adjust(bundle, p, X, beta_key="skill_beta"):
    beta = bundle.get(beta_key)
    if not beta:
        return p
    d = shooter_delta(X, bundle["league_zone_fg"])
    if d is None:
        return p
    return np.clip(1 / (1 + np.exp(-(_logit(p) + beta * d))), 0.01, 0.99)


def fit_skill_beta(p, made, delta):
    """One-parameter logistic fit of beta (log loss), p = base make probability."""
    from scipy.optimize import minimize_scalar
    p, made, delta = np.asarray(p, float), np.asarray(made, float), np.asarray(delta, float)

    def loss(b):
        q = np.clip(1 / (1 + np.exp(-(_logit(p) + b * delta))), 1e-6, 1 - 1e-6)
        return -np.mean(made * np.log(q) + (1 - made) * np.log(1 - q))
    return float(minimize_scalar(loss, bounds=(0, 3), method="bounded").x)


def skillcorner_xfg(bundle, shot_quality, X, fallback):
    """Make probability of a shot actually taken: SkillCorner shotQuality (0-100) with the
    same shooter adjustment (its own beta); `fallback` where shotQuality is missing."""
    import pandas as pd
    p = pd.Series(np.asarray(shot_quality, float) / 100, index=X.index)
    adj = skill_adjust(bundle, p.fillna(0.5).to_numpy(), X, beta_key="skill_beta_skillcorner")
    return np.where(p.isna(), np.asarray(fallback, float), adj)


def set_skill_adjustment(path, league_zone_fg, beta, beta_skillcorner=None):
    """Add the shooter adjustment to a saved xFG bundle."""
    b = joblib.load(path)
    b.update({"skill_beta": float(beta), "league_zone_fg": dict(league_zone_fg),
              "skill_beta_skillcorner": None if beta_skillcorner is None else float(beta_skillcorner)})
    joblib.dump(b, path)
    return b


# --- free throws ----------------------------------------------------------------
# A shot's value also includes the free throws it draws. P(foul) comes from a small
# portable model (position + defence, see notebook 01, section 4 bis); the rest is
# measured on the 10 games: league FT% and how often a fouled shot still goes in.
FOUL_FEATURES = ["distance", "three", "d1", "n_def_6ft", "def1_closing"]


def foul_pipeline():
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer, StandardScaler
    spl = [FOUL_FEATURES.index(c) for c in ("distance", "d1")]
    return make_pipeline(SimpleImputer(strategy="median"),
                         ColumnTransformer([("spl", SplineTransformer(n_knots=4, degree=3), spl)],
                                           remainder=StandardScaler()),
                         LogisticRegression(C=0.5, max_iter=3000))


def save_foul(path, model, X_train, ft_pct, make_when_fouled):
    joblib.dump({"model": model, "features": FOUL_FEATURES, "ft_pct": ft_pct,
                 "make_when_fouled": make_when_fouled,
                 "lo": X_train[FOUL_FEATURES].quantile(0.01), "hi": X_train[FOUL_FEATURES].quantile(0.99)}, path)


def predict_foul(foul_bundle, X):
    Xc = X[FOUL_FEATURES].astype(float).clip(foul_bundle["lo"], foul_bundle["hi"], axis=1)
    return foul_bundle["model"].predict_proba(Xc)[:, 1]


def predict_xpts(bundle, X, foul_bundle=None):
    """Expected points of a shot attempt.

    Without fouls: xFG × value. With `foul_bundle`, free throws are added:
        (1 − pf) · xFG · v  +  pf · [ m · (v + ft)  +  (1 − m) · v · ft ]
    pf = P(foul), m = P(basket counts | fouled) (the and-one), ft = league FT%,
    v = 2 or 3 (a fouled miss earns v free throws, an and-one earns one).
    """
    v = np.where(X["three"].astype(float) == 1, 3, 2)
    xfg = predict_xfg(bundle, X)
    if foul_bundle is None:
        return xfg * v
    pf = predict_foul(foul_bundle, X)
    ft, m = foul_bundle["ft_pct"], foul_bundle["make_when_fouled"]
    return (1 - pf) * xfg * v + pf * (m * (v + ft) + (1 - m) * v * ft)


def xpts_from_xfg(xfg, X, foul_bundle):
    """Same free-throw formula as `predict_xpts`, but for a given make probability
    (e.g. SkillCorner's shotQuality / 100 for a shot that was actually taken)."""
    v = np.where(X["three"].astype(float) == 1, 3, 2)
    pf = predict_foul(foul_bundle, X)
    ft, m = foul_bundle["ft_pct"], foul_bundle["make_when_fouled"]
    return (1 - pf) * np.asarray(xfg) * v + pf * (m * (v + ft) + (1 - m) * v * ft)
