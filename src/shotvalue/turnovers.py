"""Pass turnover risk: how likely is a pass to a given teammate to be picked off?

Learned on the real passes of the 10 games (frontcourt, no inbounds). For an
intercepted pass SkillCorner does not say who it was meant for, so the intended
receiver is the teammate best aligned with the passer -> interception point.
"""
import numpy as np
import pandas as pd

from . import features, options
from .data import load_table
from .tracking import frames_for

RISK_FEATURES = ["lane_min_def", "lane_n4", "pass_dist", "d1_receveur", "pression_passeur"]


def pass_moments():
    p = load_table("passes")
    p = p[(p.inbounds != True) & (p.backcourt != True)].copy()
    p["turnover"] = p.turnover.astype(bool)
    return p


def _pseudo(p):
    return p[["id", "gameId", "startFrame", "period", "offTeamId", "defTeamId", "passerId", "shotClock"]].rename(
        columns={"passerId": "shooterId"})


def risk_features(c, pos):
    """Add the turnover-risk features to a candidate table (options.candidate_features output,
    BEFORE the kinematic projection): defenders within 4 ft of the pass line, pressure on the
    passer, receiver's nearest defender now."""
    defs = pos[(pos.lag == 0) & (pos.role == "def")][["shotId", "x", "y"]].rename(columns={"x": "dx", "y": "dy"})
    lane = c[c.role == "off"][["shotId", "playerId", "sx", "sy", "x", "y"]].merge(defs, on="shotId")
    lane["d"] = options._point_segment_dist(lane.dx, lane.dy, lane.sx, lane.sy, lane.x, lane.y, margin=4.0)
    n4 = lane.assign(close=lane.d < 4).groupby(["shotId", "playerId"]).close.sum().rename("lane_n4").reset_index()
    c = c.drop(columns=[k for k in ("lane_n4", "pression_passeur", "d1_receveur") if k in c]).merge(
        n4, on=["shotId", "playerId"], how="left")
    passer = c[c.role == "shooter"][["shotId", "d1"]].rename(columns={"d1": "pression_passeur"})
    c = c.merge(passer, on="shotId", how="left")
    c["d1_receveur"] = c.d1
    return c


def add_risk(cands, pos, model):
    """Turnover probability of the pass to each teammate (0 for the shooter's own shot)."""
    c = risk_features(cands, pos)
    c["p_perte"] = 0.0
    mate = c.role == "off"
    c.loc[mate, "p_perte"] = predict_risk(model, c[mate])
    return c


def pass_features(p, signs, skill):
    """One row per pass: features of the pass towards its (intended) receiver + turnover flag."""
    pseudo = _pseudo(p)
    fr = frames_for(pseudo, "startFrame", lags=(0, 5, 10), name="all_pass_frames")
    pos = features.release_positions(pseudo, fr, signs)
    c = options.candidate_features(pos, skill, pseudo[["id", "shotClock"]].rename(columns={"id": "shotId"}))

    c = risk_features(c, pos)

    # intended receiver
    target = p.set_index("id").receiverId.dropna().astype(int)
    tov = p[p.turnover]
    end = frames_for(tov.rename(columns={"endFrame": "ef"}), "ef", lags=(0,), name="pass_end_frames")
    ball = end[end.playerId == -1][["gameId", "frameIdx", "x", "y"]]
    b = tov[["id", "gameId", "endFrame", "period", "offTeamId"]].merge(
        ball.rename(columns={"frameIdx": "endFrame", "x": "bx", "y": "by"}), on=["gameId", "endFrame"])
    b = b.merge(signs, on=["gameId", "period", "offTeamId"], how="left")
    b["bx"], b["by"] = b.bx * b.sign.fillna(1), b.by * b.sign.fillna(1)
    m = c[c.role == "off"].merge(b[["id", "bx", "by"]].rename(columns={"id": "shotId"}), on="shotId")
    ux, uy = m.bx - m.sx, m.by - m.sy
    vx, vy = m.x - m.sx, m.y - m.sy
    m["cos"] = (ux * vx + uy * vy) / (np.hypot(ux, uy) * np.hypot(vx, vy) + 1e-9)
    m = m.dropna(subset=["cos"])
    intended = m.loc[m.groupby("shotId").cos.idxmax()].set_index("shotId").playerId
    target = pd.concat([target, intended])

    c["cible"] = c.shotId.map(target)
    rows = c[(c.role == "off") & (c.playerId == c.cible)].copy()
    rows = rows.drop(columns=["d1_receveur"]).assign(d1_receveur=rows.d1)
    rows["turnover"] = rows.shotId.map(p.set_index("id").turnover)
    rows["gameId"] = rows.shotId.map(p.set_index("id").gameId)
    return rows, c


def _log_distances(X):
    """Distances act on a log scale: going from 1 to 3 ft matters more than from 10 to 12."""
    X = np.asarray(X, float)
    return np.column_stack([np.log1p(np.clip(X[:, 0], 0, 30)), X[:, 1], np.log1p(np.clip(X[:, 2], 0, 90)),
                            np.log1p(np.clip(X[:, 3], 0, 30)), np.log1p(np.clip(X[:, 4], 0, 30))])


def risk_pipeline():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    return make_pipeline(FunctionTransformer(_log_distances), StandardScaler(),
                         LogisticRegression(C=0.5, max_iter=2000))


def predict_risk(model, X):
    if len(X) == 0:                     # frame without tracked teammates (tracking gap)
        return np.empty(0)
    return model.predict_proba(X[RISK_FEATURES].astype(float).fillna(X[RISK_FEATURES].median()).to_numpy())[:, 1]
