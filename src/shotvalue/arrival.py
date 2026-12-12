"""Where will the defence be when the ball arrives?

Kinematic close-out model (in the spirit of time-to-arrival / pitch-control
models, e.g. Spearman 2017, and Blom 2026 on this same ACB data):

* every defender keeps his current velocity for a reaction time `reaction`;
* then the defender who can reach the receiver first runs straight at him at
  `vmax`, stopping `floor` feet away (a close-out does not run through the shooter);
* the other defenders stay where their momentum took them.

All parameters are calibrated on real passes that led to a catch-and-shoot
(see notebook 04), not assumed.
"""
import numpy as np
import pandas as pd


def project_defenders(defs, target, T, reaction, vmax, floor):
    """defs: DataFrame with x, y, vx, vy (one row per defender). target: (x, y).
    Returns predicted positions after T seconds and the id (index) of the closer."""
    r = min(reaction, T)
    px, py = defs.x + defs.vx * r, defs.y + defs.vy * r
    dx, dy = target[0] - px, target[1] - py
    dist = np.hypot(dx, dy)
    run = vmax * max(T - reaction, 0.0)
    # time each defender would need to get within `floor` of the target
    arrive = np.maximum(dist - floor, 0) / vmax
    closer = arrive.idxmin()
    out = pd.DataFrame({"x": px, "y": py}, index=defs.index)
    d = dist[closer]
    if d > floor:
        step = min(run, d - floor)
        out.loc[closer, "x"] = px[closer] + dx[closer] / d * step
        out.loc[closer, "y"] = py[closer] + dy[closer] / d * step
    return out, closer


def velocities(now, before, dt):
    """Per-player velocity (ft/s) from two position snapshots dt seconds apart."""
    v = now.merge(before[["playerId", "x", "y"]], on="playerId", suffixes=("", "_b"), how="left")
    v["vx"] = ((v.x - v.x_b) / dt).fillna(0.0)
    v["vy"] = ((v.y - v.y_b) / dt).fillna(0.0)
    return v.drop(columns=["x_b", "y_b"])


# calibrated in notebook 04 on 555 real pass -> catch-and-shoot sequences (leave-one-game-out)
PARAMS = {"reaction": 0.5, "vmax": 11.0, "floor": 4.0, "receiver_lead": 1.0}


def project_positions(def_xy, def_v, target, T, reaction, vmax, floor):
    """Vectorised kinematic projection over many situations.

    def_xy, def_v: (n, 5, 2) positions / velocities; target: (n, 2); T: (n,).
    Returns predicted defender positions (n, 5, 2), the index of the closer (n,)
    and how far he ran (n,). Only the first-arriving defender closes out.
    """
    r = np.minimum(reaction, T)[:, None, None]
    p = def_xy + def_v * r
    vec = target[:, None, :] - p
    dist = np.linalg.norm(vec, axis=2)
    dist = np.where(np.isnan(dist), np.inf, dist)
    closer = np.argmin(dist, axis=1)
    rows = np.arange(len(T))
    dc = dist[rows, closer]
    run = vmax * np.maximum(T - reaction, 0)
    step = np.where(np.isfinite(dc) & (dc > floor), np.minimum(run, dc - floor), 0.0)
    p[rows, closer] += vec[rows, closer] / np.maximum(dc, 1e-9)[:, None] * step[:, None]
    return p, closer, step


def predict_close_distances(def_xy, def_v, target, T, reaction, vmax, floor):
    """(n, 5) predicted defender-to-target distances after T seconds."""
    p, _, _ = project_positions(def_xy.copy(), def_v, target, T, reaction, vmax, floor)
    return np.linalg.norm(target[:, None, :] - p, axis=2)
