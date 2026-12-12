"""Tracking-derived context at the moment of a shot.

All geometry is in the event convention (attacking hoop at x = HOOP_X, y = 0).
"""
import numpy as np
import pandas as pd

from .court import HOOP_X
from .tracking import FPS


def release_positions(shots, frames, signs, lags=(0, 5, 10)):
    """Every player (and the ball) around each shot, normalised to the event
    convention, tagged with role: shooter / off / def / ball."""
    key = shots[["id", "gameId", "startFrame", "period", "offTeamId", "defTeamId", "shooterId"]]
    key = key.merge(signs, on=["gameId", "period", "offTeamId"], how="left")
    key["sign"] = key.sign.fillna(1)
    parts = []
    for lag in lags:
        k = key.drop(columns="period").assign(frameIdx=key.startFrame - lag, lag=lag)
        parts.append(frames.merge(k, on=["gameId", "frameIdx"]))
    p = pd.concat(parts, ignore_index=True)
    p["x"], p["y"] = p.x * p.sign, p.y * p.sign
    p["role"] = np.select(
        [p.playerId == -1, p.playerId == p.shooterId, p.teamId == p.offTeamId, p.teamId == p.defTeamId],
        ["ball", "shooter", "off", "def"], "unknown")
    return p.rename(columns={"id": "shotId"})


def _angle_deg(ax, ay, bx, by):
    cos = (ax * bx + ay * by) / (np.hypot(ax, ay) * np.hypot(bx, by) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def release_features(pos, lag=10):
    """One row per shot with defender context computed from tracking.

    d1 / d2          distance (ft) of nearest / second-nearest defender to the shooter
    n_def_6ft        defenders within 6 ft
    def1_angle       angle between shooter->hoop and shooter->nearest defender
                     (0 = defender squarely between shooter and hoop, 180 = behind)
    def1_closing     ft/s the nearest defender closed on the shooter over the last `lag` frames
    n_detected       players actually seen by the camera at release (of 10)
    """
    now = pos[pos.lag == 0]
    before = pos[pos.lag == lag]
    rows = []
    for sid, g in now.groupby("shotId"):
        sh = g[g.role == "shooter"]
        if sh.empty:
            continue
        sx, sy = sh.x.iloc[0], sh.y.iloc[0]
        d = g[g.role == "def"].assign(dist=lambda t: np.hypot(t.x - sx, t.y - sy)).sort_values("dist")
        players = g[g.role.isin(["shooter", "off", "def"])]
        r = {"shotId": sid, "track_x": sx, "track_y": sy,
             "shooter_speed": sh.speed.iloc[0], "shooter_detected": sh.isDetected.iloc[0],
             "n_detected": int(players.isDetected.sum()), "n_players": len(players)}
        if len(d):
            d1 = d.iloc[0]
            r.update(d1=d1.dist, d2=d.dist.iloc[1] if len(d) > 1 else np.nan,
                     n_def_6ft=int((d.dist <= 6).sum()), def1_id=d1.playerId,
                     def1_detected=d1.isDetected, def1_pred_error=d1.predError,
                     def1_angle=_angle_deg(HOOP_X - sx, -sy, d1.x - sx, d1.y - sy))
            b = before[before.shotId == sid]
            bs, bd = b[b.role == "shooter"], b[b.playerId == d1.playerId]
            if len(bs) and len(bd):
                dist_before = np.hypot(bd.x.iloc[0] - bs.x.iloc[0], bd.y.iloc[0] - bs.y.iloc[0])
                r["def1_closing"] = (dist_before - d1.dist) / (lag / FPS)
        rows.append(r)
    return pd.DataFrame(rows)
