"""Defenders judged on the whole option set.

At each shot, every defender has a *normal spot*: on the line from his assigned
man to the hoop, at the distance defenders usually keep given how far that man
is from the ball (measured on the data; the idea follows Franks et al. 2015).
A defender far from it is helping or rotating. To value that decision we replay
the moment with him put back on his normal spot and recompute the offence's best
option (shot taken or any pass, kinematic defence, free throws included):

    help value = V(defender back home) − V(actual)

Positive: his help took more away than it opened (good help).
Negative: it opened a better option than the one it closed (bad help).
"""
import numpy as np
import pandas as pd

from . import court as C
from . import model as xm
from . import options
from .data import canonical_ids, load_table


def assignments(shots):
    """Defender -> assigned offensive player at each shot release (SkillCorner matchups)."""
    mu = load_table("matchups")
    alias = canonical_ids()
    for c in ("defPlayerId", "offPlayerId"):
        mu[c] = mu[c].map(lambda p: alias.get(p, p))
    k = shots[["id", "chanceId", "startFrame"]].merge(
        mu[["chanceId", "startFrame", "endFrame", "defPlayerId", "offPlayerId"]]
        .rename(columns={"startFrame": "m0", "endFrame": "m1"}), on="chanceId")
    k = k[(k.m0 <= k.startFrame) & (k.m1 >= k.startFrame)]
    return k.drop_duplicates(["id", "defPlayerId"])[["id", "defPlayerId", "offPlayerId"]].rename(columns={"id": "shotId"})


def _geometry(pos, assign):
    now = pos[pos.lag == 0]
    d = (assign.merge(now[["shotId", "playerId", "x", "y"]].rename(columns={"playerId": "defPlayerId", "x": "dx", "y": "dy"}),
                      on=["shotId", "defPlayerId"])
         .merge(now[["shotId", "playerId", "x", "y", "role"]].rename(columns={"playerId": "offPlayerId", "x": "ox", "y": "oy"}),
                on=["shotId", "offPlayerId"])
         .merge(now[now.role == "shooter"][["shotId", "x", "y"]].rename(columns={"x": "bx", "y": "by"}), on="shotId"))
    d["man_ball"] = np.hypot(d.ox - d.bx, d.oy - d.by)
    hx, hy = C.HOOP_X - d.ox, -d.oy
    d["L"] = np.hypot(hx, hy)
    d["ux"], d["uy"] = hx / d.L, hy / d.L
    d["along"] = (d.dx - d.ox) * d.ux + (d.dy - d.oy) * d.uy
    return d


def normal_spot_curve(pos, assign, bins=(0, 5, 10, 15, 20, 25, 30, 40)):
    """Where defenders usually stand, measured on the data.

    Off the ball: median distance from his man towards the hoop, by how far the man
    is from the ball (help-side defenders sag). On the shooter: the median contest
    distance at release. Returns {"centres", "gaps", "on_ball"}."""
    d = _geometry(pos, assign)
    off = d[d.role == "off"]
    g = off.groupby(pd.cut(off.man_ball, bins), observed=True).agg(c=("man_ball", "median"), a=("along", "median"))
    return {"centres": g.c.to_numpy(), "gaps": g.a.to_numpy(),
            "on_ball": float(d[d.role == "shooter"].along.median())}


def normal_spots(pos, assign, curve):
    d = _geometry(pos, assign)
    gap = np.where(d.role == "shooter", curve["on_ball"], np.interp(d.man_ball, curve["centres"], curve["gaps"]))
    gap = np.minimum(gap, np.maximum(d.L - 2.0, 0))        # never behind the hoop
    d["nx"], d["ny"] = d.ox + d.ux * gap, d.oy + d.uy * gap
    d["deviation"] = np.hypot(d.dx - d.nx, d.dy - d.ny)
    return d


def option_values(pos, shot_clock, skill, bundle, foul, pass_speed, catch_time, risk_model=None, lane_min=2.0,
                  max_dist=28.5):
    """Per moment: value of the shot taken, of the best pass, and V = max of both.
    With `risk_model` (notebook 08) each pass is weighted by (1 - turnover risk); without it,
    passes with a defender within `lane_min` ft of the lane are excluded (old rule)."""
    from .turnovers import add_risk
    c = options.candidate_features(pos, skill, shot_clock)
    if risk_model is not None:
        c = add_risk(c, pos, risk_model)
    c = options.apply_kinematic(c, pos, skill, pass_speed, catch_time)
    c["xpts"] = xm.predict_xpts(bundle, c, foul)
    if risk_model is not None:
        c["xpts"] = (1 - c.p_perte) * c.xpts
        ok = (c.role == "shooter") | (c.distance <= max_dist)
    else:
        ok = (c.role == "shooter") | ((c.lane_min_def >= lane_min) & (c.distance <= max_dist))
    taken = c[c.role == "shooter"].groupby("shotId").xpts.first()
    best = c[(c.role == "off") & ok].groupby("shotId").xpts.max()
    out = pd.DataFrame({"taken": taken, "best_pass": best})
    out["V"] = out[["taken", "best_pass"]].max(axis=1)
    return out


def help_values(pos, shots, skill, bundle, foul, pass_speed, catch_time, curve, min_deviation=4.0, risk_model=None):
    """One row per (shot, defender away from his normal spot) with the help value."""
    assign = assignments(shots)
    spots = normal_spots(pos, assign, curve)
    movers = spots[spots.deviation >= min_deviation].copy()
    movers["cfId"] = movers.shotId + "|" + movers.defPlayerId.astype(str)

    # counterfactual moments: same frame, that one defender standing on his normal spot (no momentum)
    base = pos[pos.shotId.isin(movers.shotId)]
    cf = movers[["shotId", "cfId", "defPlayerId", "nx", "ny"]].merge(base, on="shotId")
    hit = cf.playerId == cf.defPlayerId
    cf.loc[hit, "x"], cf.loc[hit, "y"] = cf.loc[hit, "nx"], cf.loc[hit, "ny"]
    cf = cf.drop(columns=["shotId", "defPlayerId", "nx", "ny"]).rename(columns={"cfId": "shotId"})

    clock = shots[["id", "shotClock"]].rename(columns={"id": "shotId"})
    clock_cf = movers[["shotId", "cfId"]].merge(clock, on="shotId")[["cfId", "shotClock"]].rename(columns={"cfId": "shotId"})
    actual = option_values(base, clock, skill, bundle, foul, pass_speed, catch_time, risk_model)
    counter = option_values(cf, clock_cf, skill, bundle, foul, pass_speed, catch_time, risk_model)

    movers = movers.join(actual.add_suffix("_actual"), on="shotId").join(counter.add_suffix("_home"), on="cfId")
    movers["help_value"] = movers.V_home - movers.V_actual
    movers["on_shooter"] = movers.role == "shooter"
    return movers
