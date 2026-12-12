"""End-to-end build: data -> models -> shot decisions, without the notebooks.

    shotvalue build            # train the 3 models, score every shot, print the headline numbers

Steps (each one is also a function you can call):
1. `shot_table`      shots + tracking context at release (notebook 01, sections 1-2)
2. `train_xfg`       portable expected-FG model, a "student" of SkillCorner shotQuality (nb 01 §5)
3. `train_foul`      probability that a shot draws a foul + free-throw constants (nb 01 §4 bis)
4. `train_turnover`  probability that a pass is lost (nb 08)
5. `shot_options`    value of every option at release: shoot, or pass to each teammate (nb 02 §3)
6. `decisions`       per shot: taken vs best option, "better pass available", "too early" (nb 02 §4)
"""
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd

from . import arrival, court as C, data, features, model as xm, options, paths, sequences as sq, tracking
from . import turnovers as TO

PORTABLE = ["distance", "shot_angle", "three", "d1", "d2", "n_def_6ft", "def1_angle", "def1_closing",
            "shotClock", "shooter_zone_fg", "shooter_zone_log_att"]
MONO = {"distance": -1, "d1": 1, "d2": 1, "def1_closing": -1, "shooter_zone_fg": 1, "shooter_zone_log_att": 1}
MAX_DIST = 28.5      # ft: no training shot beyond this, so pass options further out are not scored
THRESHOLD = 0.2      # pt: a pass (or keeping the ball) must be worth this much more to flag the shot
XFG_FILE, FOUL_FILE, TURNOVER_FILE = "xfg_portable.joblib", "foul.joblib", "turnover.joblib"


def _student():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(learning_rate=0.04, max_iter=300, max_depth=3, min_samples_leaf=30,
                                         monotonic_cst={c: MONO.get(c, 0) for c in PORTABLE}, random_state=0)


# 1. ------------------------------------------------------------------------------------------
def shot_table():
    """Shots with tracking features at release. Returns a dict (shots, frames, signs, pos, skill, df, fit)."""
    shots = data.load_shots()
    frames = tracking.frames_for_shots(shots)
    signs = tracking.orientation_signs(shots, frames)
    pos = features.release_positions(shots, frames, signs)
    skill = data.season_zone_skill()
    df = shots.merge(features.release_features(pos), left_on="id", right_on="shotId")
    df = df.merge(skill, left_on=["shooterId", "zone"], right_on=["playerId", "zone"], how="left")
    df["shooter_zone_fg"] = df.shooter_zone_fg.fillna(df.zone.map(skill.groupby("zone").rare_prior_fg.first()))
    df["league_zone_fg"] = df.zone.map(skill.groupby("zone").league_zone_fg.first())
    df["shooter_zone_log_att"] = np.log1p(df.zone_attempts.fillna(0))
    df["shot_angle"] = np.degrees(np.arctan2(df.y.abs(), df.x - C.HOOP_X))
    fit = df[~df.fouled_miss & (df.distance < 35)].copy()        # counted field goals, no heaves
    fit["made"] = fit.outcome.astype(int)
    return {"shots": shots, "frames": frames, "signs": signs, "pos": pos, "skill": skill, "df": df, "fit": fit}


# 2-4. ----------------------------------------------------------------------------------------
def train_xfg(fit, path=None):
    """Portable model trained to reproduce SkillCorner shotQuality (smoother target than 0/1)."""
    X = fit[PORTABLE].astype(float)
    has_sq = fit.shotQuality.notna().to_numpy()
    lo, hi = X.quantile(0.01), X.quantile(0.99)
    model = _student().fit(X[has_sq].clip(lo, hi, axis=1), (fit.shotQuality / 100).to_numpy()[has_sq])
    path = path or paths.MODELS_DIR / XFG_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    xm.save(path, model, PORTABLE, X[has_sq], "SkillCorner student (portable)")
    # who is shooting: one coefficient fitted on actual makes (student never saw the makes)
    bundle = xm.load(path)
    league = fit.groupby("zone").league_zone_fg.first().to_dict()
    delta = xm.shooter_delta(fit, league)
    beta = xm.fit_skill_beta(xm.predict_xfg(bundle, fit), fit.made, delta)
    sk = fit.shotQuality.notna().to_numpy()
    beta_sk = xm.fit_skill_beta(fit.shotQuality[sk] / 100, fit.made[sk], delta[sk])
    return xm.set_skill_adjustment(path, league, beta, beta_sk)


def evaluate_xfg(fit):
    """Leave-one-game-out log loss: SkillCorner shotQuality vs our portable student, each
    without and with the shooter adjustment (beta refitted inside each fold)."""
    from sklearn.metrics import log_loss
    from sklearn.model_selection import LeaveOneGroupOut
    X, y, g = fit[PORTABLE].astype(float), fit.made.to_numpy(), fit.gameId.to_numpy()
    teacher = (fit.shotQuality / 100).to_numpy()
    delta = xm.shooter_delta(fit, fit.groupby("zone").league_zone_fg.first().to_dict())
    shift = lambda p, b, d: 1 / (1 + np.exp(-(xm._logit(p) + b * d)))
    sk = np.where(np.isnan(teacher), fit.league_zone_fg, teacher)
    student, student_adj, sk_adj = (np.full(len(fit), np.nan) for _ in range(3))
    for tr, te in LeaveOneGroupOut().split(X, y, g):
        trs = tr[~np.isnan(teacher[tr])]
        reg = _student().fit(X.iloc[trs], teacher[trs])
        student[te] = reg.predict(X.iloc[te])
        b = xm.fit_skill_beta(np.clip(reg.predict(X.iloc[tr]), 0.01, 0.99), y[tr], delta[tr])
        student_adj[te] = shift(student[te], b, delta[te])
        sk_adj[te] = shift(sk[te], xm.fit_skill_beta(sk[tr], y[tr], delta[tr]), delta[te])
    zone = fit.league_zone_fg.to_numpy()
    ll = lambda p: float(log_loss(y, np.clip(p, 0.01, 0.99)))
    return {"model_shots": int(len(fit)), "log_loss_skillcorner": ll(sk), "log_loss_student": ll(student),
            "log_loss_zone": ll(zone), "log_loss_student_shooter": ll(student_adj),
            "log_loss_skillcorner_shooter": ll(sk_adj)}


def train_foul(df, path=None):
    f = df[df.distance < 35].copy()                    # all attempts, fouled misses included
    f["three"] = f.three.astype(float)
    Xf = f[xm.FOUL_FEATURES].astype(float)
    model = xm.foul_pipeline().fit(Xf, f.fouled.astype(int).to_numpy())
    ft_pct = float(data.load_table("free_throws").outcome.mean())
    make_fouled = float(f[f.fouled].outcome.mean())
    path = path or paths.MODELS_DIR / FOUL_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    xm.save_foul(path, model, Xf, ft_pct, make_fouled)
    return xm.load(path)


def train_turnover(signs, skill, path=None):
    rows, _ = TO.pass_features(TO.pass_moments(), signs, skill)
    X = rows[TO.RISK_FEATURES].astype(float).fillna(rows[TO.RISK_FEATURES].median())
    y = rows.turnover.astype(int).to_numpy()
    bundle = {"model": TO.risk_pipeline().fit(X.to_numpy(), y), "features": TO.RISK_FEATURES,
              "n_passes": len(rows), "n_pertes": int(y.sum())}
    path = path or paths.MODELS_DIR / TURNOVER_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return bundle


def load_models():
    """(xfg bundle, foul bundle, turnover bundle) from paths.MODELS_DIR; run `shotvalue build` first."""
    m = paths.MODELS_DIR
    missing = [f for f in (XFG_FILE, FOUL_FILE, TURNOVER_FILE) if not (m / f).exists()]
    if missing:
        raise FileNotFoundError(f"models missing in {m}: {missing}. Run `shotvalue build` first.")
    return xm.load(m / XFG_FILE), xm.load(m / FOUL_FILE), joblib.load(m / TURNOVER_FILE)


# 5-6. ----------------------------------------------------------------------------------------
def pass_calibration(shots):
    """Pass speed (ft/s) and catch-to-release time (s), both measured on the data."""
    p = data.load_table("passes")
    p = p[(p.complete == True) & (p.endFrame > p.startFrame) & (p.distance > 8)]  # noqa: E712
    speed = float((p.distance / ((p.endFrame - p.startFrame) / tracking.FPS)).median())
    catch = float(shots[shots.catchAndShoot == True].releaseTime.median())        # noqa: E712
    return speed, catch


def shot_options(t, xfg, foul, risk):
    """One row per (shot, option): the shooter's own shot and a pass to each teammate.

    value = (1 - turnover risk) x expected points (free throws included); the defence
    recovers during the pass (kinematic model, notebook 04)."""
    speed, catch = pass_calibration(t["shots"])
    c = options.candidate_features(t["pos"], t["skill"], t["shots"][["id", "shotClock"]].rename(columns={"id": "shotId"}))
    c = TO.add_risk(c, t["pos"], risk["model"])
    c = options.apply_kinematic(c, t["pos"], t["skill"], speed, catch, dict(arrival.PARAMS))
    c["xfg"] = xm.predict_xfg(xfg, c)
    c["xpts"] = (1 - c.p_perte) * xm.predict_xpts(xfg, c, foul)
    c["p_score"] = (1 - c.p_perte) * c.xfg
    c["valid"] = (c.role == "shooter") | ((c.role == "off") & (c.distance <= MAX_DIST))
    return c


def decisions(t, c, xfg, foul):
    """Per shot: value of the shot taken vs the best pass, and vs keeping the ball.

    One value per shot taken, used everywhere (verdicts, coach index, app, replay at the
    release): SkillCorner shotQuality, adjusted for who is shooting, free throws included.
    It is the better model for a shot that actually happened (log loss 0.612 vs 0.640).
    Passes are hypothetical shots, so they can only be valued with our portable model.
    `xpts_taken_model` keeps our model's value of the same shot, for reference."""
    shots = t["shots"]
    S = shots.set_index("id")
    taken = c[c.role == "shooter"].set_index("shotId")
    mates = c[(c.role == "off") & c.valid]
    best = mates.loc[mates.groupby("shotId").xpts.idxmax()].set_index("shotId")
    res = pd.DataFrame({"xpts_taken_model": taken.xpts, "best_pass": best.xpts, "best_pass_player": best.playerId,
                        "best_pass_zone": best.zone, "open_passes": mates.groupby("shotId").size()})
    res = res.join(S[["gameId", "period", "startFrame", "startGameClock", "shooterId", "offTeamId", "complexShotType",
                      "shotClock", "three", "outcome", "value", "zone"]])
    res["open_passes"] = res.open_passes.fillna(0)
    res = res[(res.complexShotType != "tip") & (S.distance.reindex(res.index) < 35)]
    tk = taken.reindex(res.index)
    sk_xfg = xm.skillcorner_xfg(xfg, S.shotQuality.reindex(res.index), tk, fallback=tk.xfg)   # + who is shooting
    res["xfg_taken"] = sk_xfg
    res["xpts_taken"] = xm.xpts_from_xfg(sk_xfg, tk, foul)
    res["xpts_taken_sk"] = res.xpts_taken                    # same value (name kept for older callers)
    res["gap"] = res.xpts_taken - res.best_pass
    res["better_pass"] = res.gap < -THRESHOLD
    # keeping the ball: value of the rest of the possession, SkillCorner values too
    cont, _ = options.continuation_curve(sq.chance_outcomes(shots).points_attendus)
    # shot clock at the release, robust to the reset that sometimes happens on the release frame;
    # unknown clock -> no "keep the ball" value and no "too early" verdict (rather than assuming 24 s)
    res["shotClock"] = tracking.release_shot_clock(shots, t["frames"]).reindex(res.index)
    res["time_left"] = np.fmin(res.shotClock, res.startGameClock).where(res.shotClock.notna()).clip(0, 24)
    res["keep_value"] = np.where(res.time_left.notna(), cont.predict(res.time_left.fillna(24)), np.nan)
    res["too_early"] = res.xpts_taken_sk < res.keep_value - THRESHOLD
    return res


def summary(res, evaluation=None):
    out = {"shots": int(len(res)), "better_pass_share": float(res.better_pass.mean()),
           "too_early_share": float(res.too_early.mean()), "mean_gap": float(res.gap.mean())}
    if evaluation:
        out.update(evaluation)
    return out


def build(evaluate=True, verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    t0 = time.time()
    say(f"data: {paths.DATA_DIR}")
    t = shot_table()
    say(f"[1/5] {len(t['shots'])} shots, {len(t['fit'])} counted field goals with tracking context")
    xfg = train_xfg(t["fit"])
    ev = evaluate_xfg(t["fit"]) if evaluate else None
    say(f"[2/5] expected-FG model saved · shooter adjustment beta {xfg['skill_beta']:.2f}" +
        (f" · leave-one-game-out log loss: student {ev['log_loss_student']:.4f} -> {ev['log_loss_student_shooter']:.4f} "
         f"with the shooter, SkillCorner {ev['log_loss_skillcorner']:.4f} -> {ev['log_loss_skillcorner_shooter']:.4f}, "
         f"zone {ev['log_loss_zone']:.4f}" if ev else ""))
    foul = train_foul(t["df"])
    say(f"[3/5] foul model saved · FT {foul['ft_pct']:.1%}, and-one {foul['make_when_fouled']:.1%}")
    risk = train_turnover(t["signs"], t["skill"])
    say(f"[4/5] turnover model saved · {risk['n_passes']} passes, {risk['n_pertes']} lost")
    c = shot_options(t, xfg, foul, risk)
    res = decisions(t, c, xfg, foul)
    paths.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    res.to_parquet(paths.CACHE_DIR / "shot_decisions.parquet")
    c.to_parquet(paths.CACHE_DIR / "shot_options.parquet")
    s = summary(res, ev)
    s["skill_beta"], s["skill_beta_skillcorner"] = xfg["skill_beta"], xfg["skill_beta_skillcorner"]
    (paths.CACHE_DIR / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    say(f"[5/5] {s['shots']} shots scored · better pass available {s['better_pass_share']:.0%} · "
        f"too early {s['too_early_share']:.0%} · {time.time() - t0:.0f} s")
    return s


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="shotvalue build", description="Train the models and score every shot.")
    ap.add_argument("--no-eval", action="store_true", help="skip the leave-one-game-out evaluation")
    build(evaluate=not ap.parse_args(argv).no_eval)


if __name__ == "__main__":
    main(sys.argv[1:])
