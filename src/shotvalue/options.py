"""Shot options at the moment of release: the shot taken vs a pass-and-shoot to
each teammate, all valued with the same portable expected-FG model.

A teammate's option is scored *after* the ball would reach him: during the pass
flight plus the catch-and-release time, his nearest defender closes out at the
speed observed in the `closeouts` table.
"""
import numpy as np
import pandas as pd

from . import court as C
from .tracking import FPS


def _point_segment_dist(px, py, ax, ay, bx, by, margin=0.0):
    """Distance from points to segments, ignoring `margin` feet at each end
    (the defenders on the passer and on the receiver are not in the lane)."""
    abx, aby = bx - ax, by - ay
    length = np.hypot(abx, aby) + 1e-9
    lo = np.minimum(margin / length, 0.5)
    t = np.clip(((px - ax) * abx + (py - ay) * aby) / length**2, lo, 1 - lo)
    return np.hypot(px - (ax + t * abx), py - (ay + t * aby))


def candidate_features(pos, skill, frames_shotclock, lag=10):
    """One row per (shot, offensive player) with the portable features computed as
    if that player shot right now, plus pass geometry from the shooter."""
    now, before = pos[pos.lag == 0], pos[pos.lag == lag]
    cand = now[now.role.isin(["shooter", "off"])][["shotId", "playerId", "role", "x", "y", "isDetected"]]
    defs = now[now.role == "def"][["shotId", "playerId", "x", "y"]].rename(
        columns={"playerId": "defId", "x": "dx", "y": "dy"})
    pairs = cand.merge(defs, on="shotId")
    pairs["dist"] = np.hypot(pairs.dx - pairs.x, pairs.dy - pairs.y)
    pairs = pairs.sort_values(["shotId", "playerId", "dist"])
    pairs["rank"] = pairs.groupby(["shotId", "playerId"]).cumcount()

    first = pairs[pairs["rank"] == 0].set_index(["shotId", "playerId"])
    second = pairs[pairs["rank"] == 1].set_index(["shotId", "playerId"]).dist
    out = first[["role", "x", "y", "isDetected", "defId", "dx", "dy", "dist"]].rename(columns={"dist": "d1"})
    out["d2"] = second
    out["n_def_6ft"] = (pairs.dist <= 6).groupby([pairs.shotId, pairs.playerId]).sum()
    out = out.reset_index()

    out["distance"] = np.hypot(out.x - C.HOOP_X, out.y)
    out["shot_angle"] = np.degrees(np.arctan2(out.y.abs(), out.x - C.HOOP_X))
    out["three"] = C.is_three_xy(out.x, out.y).astype(float)
    hx, hy, vx, vy = C.HOOP_X - out.x, -out.y, out.dx - out.x, out.dy - out.y
    cos = (hx * vx + hy * vy) / (np.hypot(hx, hy) * np.hypot(vx, vy) + 1e-9)
    out["def1_angle"] = np.degrees(np.arccos(np.clip(cos, -1, 1)))

    # closing speed of that same defender on that same player over the last `lag` frames
    b = before[["shotId", "playerId", "x", "y"]]
    prev = (out[["shotId", "playerId", "defId"]]
            .merge(b, on=["shotId", "playerId"])
            .merge(b.rename(columns={"playerId": "defId", "x": "pdx", "y": "pdy"}), on=["shotId", "defId"]))
    prev["def1_closing"] = (np.hypot(prev.pdx - prev.x, prev.pdy - prev.y)) / (lag / FPS)
    out = out.merge(prev[["shotId", "playerId", "def1_closing"]], on=["shotId", "playerId"], how="left")
    out["def1_closing"] = (out.def1_closing - out.d1 / (lag / FPS))

    out = out.merge(frames_shotclock, on="shotId", how="left")
    out["zone"] = C.zone_of(*C.to_uv(out.x, out.y))
    out = out.merge(skill[["playerId", "zone", "shooter_zone_fg", "zone_attempts"]], on=["playerId", "zone"], how="left")
    prior = skill.groupby("zone").rare_prior_fg.first()
    out["shooter_zone_fg"] = out.shooter_zone_fg.fillna(out.zone.map(prior))
    out["shooter_zone_log_att"] = np.log1p(out.zone_attempts.fillna(0))

    # pass geometry from the shooter (the ball handler at release)
    sh = out[out.role == "shooter"][["shotId", "x", "y"]].rename(columns={"x": "sx", "y": "sy"})
    out = out.merge(sh, on="shotId", how="left")
    out["pass_dist"] = np.hypot(out.x - out.sx, out.y - out.sy)
    lane = (out[["shotId", "playerId", "sx", "sy", "x", "y"]].merge(defs, on="shotId"))
    lane["lane"] = _point_segment_dist(lane.dx, lane.dy, lane.sx, lane.sy, lane.x, lane.y, margin=4.0)
    out = out.merge(lane.groupby(["shotId", "playerId"]).lane.min().rename("lane_min_def").reset_index(),
                    on=["shotId", "playerId"], how="left")
    return out


def apply_pass_delay(cands, pass_speed, catch_time, closeout_speed, closeout_floor):
    """Teammate options: the nearest defender closes while the ball travels.

    d1 shrinks by closeout_speed * (pass time + catch time), never below
    min(d1, closeout_floor); the defender is then counted as closing at that speed.
    """
    c = cands.copy()
    mate = c.role == "off"
    c["delay"] = np.where(mate, c.pass_dist / pass_speed + catch_time, 0.0)
    closed = np.maximum(c.d1 - closeout_speed * c.delay, np.minimum(c.d1, closeout_floor))
    c.loc[mate, "n_def_6ft"] = c.n_def_6ft - (c.d1 <= 6) + (closed <= 6)
    c.loc[mate, "def1_closing"] = np.where(closed < c.d1, closeout_speed, c.def1_closing)[mate]
    c.loc[mate, "d1"] = closed[mate]
    c["shotClock"] = c.shotClock - c.delay
    return c


def _player_kinematics(pos, role_filter, dt_frames=5):
    """Position at release and velocity (ft/s) from the `dt_frames`-earlier snapshot."""
    now = pos[(pos.lag == 0) & role_filter(pos)][["shotId", "playerId", "x", "y"]]
    before = pos[pos.lag == dt_frames][["shotId", "playerId", "x", "y"]]
    k = now.merge(before, on=["shotId", "playerId"], suffixes=("", "_b"), how="left")
    k["vx"] = ((k.x - k.x_b) / (dt_frames / FPS)).fillna(0.0)
    k["vy"] = ((k.y - k.y_b) / (dt_frames / FPS)).fillna(0.0)
    return k.drop(columns=["x_b", "y_b"])


def apply_kinematic(cands, pos, skill, pass_speed, catch_time, params=None):
    """Teammate options valued where the defence will be when he can shoot.

    Replaces `apply_pass_delay`: every defender drifts with his momentum, the first
    one able to get there closes out (see `arrival.project_positions`), and the
    receiver's spot is projected with his own velocity during the pass flight.
    """
    from . import arrival
    params = {**arrival.PARAMS, **(params or {})}
    c = cands.copy().reset_index(drop=True)
    mate = (c.role == "off").to_numpy()
    defs = _player_kinematics(pos, lambda p: p.role == "def")
    offs = _player_kinematics(pos, lambda p: p.role.isin(["off", "shooter"]))

    # defenders as (n_shots, 5, 2) arrays
    defs["k"] = defs.groupby("shotId").cumcount()
    defs = defs[defs.k < 5]
    shot_ids = c.shotId.unique()
    idx = {s: i for i, s in enumerate(shot_ids)}
    D = np.full((len(shot_ids), 5, 2), np.nan)
    Dv = np.zeros((len(shot_ids), 5, 2))
    si = defs.shotId.map(idx).to_numpy()
    D[si, defs.k, 0], D[si, defs.k, 1] = defs.x, defs.y
    Dv[si, defs.k, 0], Dv[si, defs.k, 1] = defs.vx, defs.vy

    m = c[mate].merge(offs[["shotId", "playerId", "vx", "vy"]], on=["shotId", "playerId"], how="left")
    rows = m.shotId.map(idx).to_numpy()
    flight = m.pass_dist.to_numpy() / pass_speed
    T = flight + catch_time
    tgt = (m[["x", "y"]].to_numpy()
           + m[["vx", "vy"]].fillna(0).to_numpy() * (flight * params["receiver_lead"])[:, None])
    P, closer, step = arrival.project_positions(D[rows].copy(), Dv[rows], tgt, T, params["reaction"],
                                                params["vmax"], params["floor"])
    dist = np.linalg.norm(P - tgt[:, None, :], axis=2)
    dist = np.where(np.isnan(dist), np.inf, dist)
    order = np.argsort(dist, axis=1)
    r_ = np.arange(len(m))
    near = order[:, 0]
    nx, ny = P[r_, near, 0], P[r_, near, 1]

    finite = lambda a: np.where(np.isfinite(a), a, np.nan)      # missing defenders -> NaN, not inf
    new = pd.DataFrame({"x": tgt[:, 0], "y": tgt[:, 1], "d1": finite(dist[r_, near]),
                        "d2": finite(dist[r_, order[:, 1]]), "n_def_6ft": (dist <= 6).sum(1).astype(float)})
    hx, hy, vx, vy = C.HOOP_X - new.x, -new.y, nx - new.x, ny - new.y
    cos = (hx * vx + hy * vy) / (np.hypot(hx, hy) * np.hypot(vx, vy) + 1e-9)
    new["def1_angle"] = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    new["def1_closing"] = np.where((near == closer) & (step > 0), params["vmax"], 0.0)
    new["distance"] = np.hypot(new.x - C.HOOP_X, new.y)
    new["shot_angle"] = np.degrees(np.arctan2(new.y.abs(), new.x - C.HOOP_X))
    new["three"] = C.is_three_xy(new.x, new.y).astype(float)
    new["zone"] = C.zone_of(*C.to_uv(new.x, new.y))
    new["delay"] = T
    new["shotClock"] = pd.to_numeric(m.shotClock, errors="coerce").to_numpy() - T   # horloge parfois absente
    new["playerId"] = m.playerId.to_numpy()
    new = new.merge(skill[["playerId", "zone", "shooter_zone_fg", "zone_attempts"]], on=["playerId", "zone"], how="left")
    new["shooter_zone_fg"] = new.shooter_zone_fg.fillna(new.zone.map(skill.groupby("zone").rare_prior_fg.first()))
    new["shooter_zone_log_att"] = np.log1p(new.zone_attempts.fillna(0))

    cols = ["x", "y", "d1", "d2", "n_def_6ft", "def1_angle", "def1_closing", "distance", "shot_angle", "three",
            "zone", "delay", "shotClock", "shooter_zone_fg", "shooter_zone_log_att"]
    c["delay"] = 0.0
    mate_idx = c.index[mate]          # left merges keep row order, so `new` is aligned with c[mate]
    assert len(new) == len(mate_idx)
    for col in cols:
        if col in c and col != "zone" and not pd.api.types.is_float_dtype(c[col]):
            c[col] = c[col].astype(float)          # e.g. integer tracking coordinates receive float projections
        c.loc[mate_idx, col] = new[col].to_numpy()
    return c


# --- the third option: keep the ball and run more offence ----------------------
def chance_values(shot_xpts, shots, ft_pct):
    """Value of each chance with our own shot model: sum of the expected points of its
    shots (free throws drawn included) + non-shooting free throws × league FT%.
    Chances with neither (turnovers…) are worth 0."""
    from .data import load_table
    ft = load_table("free_throws")
    val = shot_xpts.groupby(shots.set_index("id").chanceId.reindex(shot_xpts.index)).sum()
    extra = ft[ft.shotId.isna()].groupby("chanceId").size() * ft_pct
    return val.add(extra, fill_value=0)


def continuation_curve(chance_value):
    """What keeping the ball is worth, by time left (min of shot clock and game clock).

    Every half-court touch that did NOT end in a shot is a "keep the ball" decision;
    its value is what the rest of the chance produced. Fitted as a curve that can only
    rise with time left (isotonic regression), in the spirit of Goldman & Rao (2011).
    Returns (fitted model, the touches used)."""
    from sklearn.isotonic import IsotonicRegression
    from .data import load_table
    t = load_table("touches")
    ch = load_table("chances").set_index("id")
    t = t[t.chanceId.isin(ch.index[~ch.transition.astype(bool)])].copy()
    t["temps_restant"] = np.minimum((t.shotClock - t.touchTime).clip(lower=0), t.endGameClock)
    # touches ending with a full clock (just after a reset) are not a real decision
    t = t[(t.ledToShot == False) & t.temps_restant.notna() & (t.temps_restant <= 23.5)].copy()
    t["valeur_suite"] = t.chanceId.map(chance_value).fillna(0.0)
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(t.temps_restant, t.valeur_suite)
    return iso, t
