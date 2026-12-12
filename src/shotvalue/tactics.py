"""Defensive tactic detection from tracking: man-to-man vs zone, and the zone's shape.

SkillCorner does not label defensive schemes, so we infer them from how the five
defenders move during a half-court chance (sampled every 0.4 s):

* relay rate: when an attacker travels across the court (>= `travel` ft), does
  the same defender stay closest to him (man-to-man) or is he handed over to
  another defender (zone)? Hand-overs within 1 s of a screen are ignored, they
  are switches, not zone.
* formation: when the ball is on the perimeter, how the defenders are layered
  in depth from the baseline: 2 high / 3 low (2-3), 3 high / 2 low (3-2),
  1 high / 3 middle / 1 low (1-3-1)...

This is an inference, not ground truth: the thresholds are documented and the
candidates are meant to be checked on video replays.
"""
import numpy as np
import pandas as pd

from . import court as C
from .data import load_table
from .tracking import FPS, frames_for

STEP = 10                  # frames between samples (0.4 s)


def halfcourt_chances(min_seconds=4.0):
    ch = load_table("chances")
    ch = ch[(~ch.transition.astype(bool)) & ch.frontcourtFrame.notna() & ch.usable.astype(bool)].copy()
    ch["start"] = (ch.frontcourtFrame + FPS).astype(int)          # 1 s after crossing half court
    ch["end"] = (ch.endFrame - FPS // 2).astype(int)
    return ch[(ch.end - ch.start) >= min_seconds * FPS]


def sample_positions(chances, signs, name="tactics_frames"):
    """Every player and the ball, every 0.4 s, in the event orientation (attack -> hoop at -x)."""
    ev = pd.DataFrame([{"gameId": r.gameId, "chanceId": r.id, "frame": f}
                       for r in chances.itertuples() for f in range(r.start, r.end, STEP)])
    fr = frames_for(ev.rename(columns={"frame": "f"}), "f", lags=(0,), name=name)
    fr = fr.merge(ev.rename(columns={"frame": "frameIdx"}), on=["gameId", "frameIdx"])
    fr = fr.merge(chances[["id", "period", "offTeamId", "defTeamId"]].rename(columns={"id": "chanceId"}),
                  on="chanceId", suffixes=("", "_c"))
    fr = fr.merge(signs, on=["gameId", "period", "offTeamId"], how="left")
    s = fr.sign.fillna(1)
    fr["x"], fr["y"] = fr.x * s, fr.y * s
    fr["side"] = np.select([fr.playerId == -1, fr.teamId == fr.offTeamId, fr.teamId == fr.defTeamId],
                           ["ball", "off", "def"], "other")
    return fr[fr.side != "other"]


def relay_rate(pos, screen_frames, travel=12.0, screen_window=FPS):
    """Per chance: share of travelling attackers handed over to another defender (zone signature)."""
    out = {}
    for cid, g in pos.groupby("chanceId"):
        o, d = g[g.side == "off"], g[g.side == "def"]
        if o.playerId.nunique() < 5 or d.playerId.nunique() < 5:
            continue
        frames = sorted(g.frameIdx.unique())
        # nearest defender of each attacker at each sample
        m = o.merge(d[["frameIdx", "playerId", "x", "y"]].rename(columns={"playerId": "defId", "x": "dx", "y": "dy"}),
                    on="frameIdx")
        m["dist"] = np.hypot(m.x - m.dx, m.y - m.dy)
        near = m.loc[m.groupby(["frameIdx", "playerId"]).dist.idxmin(), ["frameIdx", "playerId", "defId", "x", "y"]]
        scr = screen_frames.get(cid, np.array([]))
        moved, handed = 0, 0
        for pid, t in near.sort_values("frameIdx").groupby("playerId"):
            if len(t) < 4:
                continue
            lateral = t.y.max() - t.y.min()
            if lateral < travel:
                continue
            moved += 1
            # a hand-over = the attacker's nearest defender changes, away from any screen
            chg = t.frameIdx[(t.defId != t.defId.shift()) & t.defId.shift().notna()]
            if len(scr):
                chg = chg[[np.min(np.abs(scr - f)) > screen_window for f in chg]]
            handed += int(len(chg) > 0)
        out[cid] = {"attaquants_mobiles": moved, "relais": handed,
                    "taux_relais": handed / moved if moved else np.nan, "echantillons": len(frames)}
    return pd.DataFrame.from_dict(out, orient="index")


def formation(pos, perimeter=19.0, high=19.0, low=11.0):
    """Per chance: modal layering of the 5 defenders (depth from the baseline) while
    the ball is on the perimeter (>= `perimeter` ft from the hoop)."""
    b = pos[pos.side == "ball"][["chanceId", "frameIdx", "x", "y"]].rename(columns={"x": "bx", "y": "by"})
    b = b[np.hypot(b.bx - C.HOOP_X, b.by) >= perimeter]
    d = pos[pos.side == "def"].merge(b, on=["chanceId", "frameIdx"])
    d["depth"] = d.x + C.HALF_LEN
    n = d.groupby(["chanceId", "frameIdx"]).agg(
        n=("depth", "size"), haut=("depth", lambda v: int((v >= high).sum())),
        bas=("depth", lambda v: int((v < low).sum())))
    n = n[n.n == 5]
    n["milieu"] = 5 - n.haut - n.bas
    n["forme"] = n.haut.astype(str) + "-" + n.milieu.astype(str) + "-" + n.bas.astype(str)
    mode = n.groupby("chanceId").forme.agg(lambda f: f.value_counts().index[0])
    share = n.groupby("chanceId").forme.agg(lambda f: f.value_counts(normalize=True).iloc[0])
    return pd.DataFrame({"forme_haut_milieu_bas": mode, "part_du_temps": share,
                         "echantillons_perimetre": n.groupby("chanceId").size()})


def name_shape(hmb):
    """Readable name for a high-middle-low count, e.g. '2-0-3' -> '2-3'."""
    h, m, b = (int(v) for v in hmb.split("-"))
    if (h, m, b) == (1, 3, 1):
        return "1-3-1"
    if h == 2 and m + b == 3:
        return "2-3"
    if h == 3 and m + b == 2:
        return "3-2"
    if h == 1 and m + b == 4:
        return "1-2-2 / 1-4"
    return f"autre ({hmb})"


# --- man-to-man vs zone: the abandonment signal ----------------------------------
def screen_involvement():
    """(chanceId, playerId) pairs of attackers involved in a screen: their hand-overs are switches."""
    from .data import canonical_ids
    alias = canonical_ids()
    parts = []
    for table, cols in [("picks", ["ballhandlerId", "screenerId"]), ("handoffs", ["setterId", "receiverId"]),
                        ("off_ball_screens", ["cutterId", "screenerId"])]:
        d = load_table(table)
        parts += [d[["chanceId", c]].rename(columns={c: "pid"}) for c in cols]
    inv = pd.concat(parts)
    inv["pid"] = inv.pid.map(lambda p: alias.get(p, p))
    return set(zip(inv.chanceId, inv.pid))


def abandon_rate(pos, chances, travel=15.0, follow_max=0.4, gap_min=12.0):
    """Per chance: among attackers who travel >= `travel` ft without being involved in a
    screen, share whose SkillCorner-assigned defender (at the start of the chance) lets
    them go — follows less than `follow_max` of their displacement and ends > `gap_min` ft
    away. ~0 = man-to-man, high = zone (each defender keeps his area)."""
    from .data import canonical_ids
    alias = canonical_ids()
    mu = load_table("matchups")
    for c in ("defPlayerId", "offPlayerId"):
        mu[c] = mu[c].map(lambda p: alias.get(p, p))
    inv = screen_involvement()
    ch = chances.set_index("id")
    rows = []
    for cid, g in pos.groupby("chanceId"):
        st = ch.loc[cid, "start"]
        m = mu[(mu.chanceId == cid) & (mu.startFrame <= st) & (mu.endFrame >= st)]
        if len(m) < 5:
            continue
        f0, f1 = g.frameIdx.min(), g.frameIdx.max()
        p0 = g[g.frameIdx == f0].set_index("playerId")
        p1 = g[g.frameIdx == f1].set_index("playerId")
        moved = aband = 0
        for a in m.itertuples():
            if (cid, a.offPlayerId) in inv:
                continue
            if not all(k in idx for k, idx in ((a.offPlayerId, p0.index), (a.offPlayerId, p1.index),
                                                (a.defPlayerId, p0.index), (a.defPlayerId, p1.index))):
                continue
            ax, ay = p1.at[a.offPlayerId, "x"] - p0.at[a.offPlayerId, "x"], p1.at[a.offPlayerId, "y"] - p0.at[a.offPlayerId, "y"]
            if np.hypot(ax, ay) < travel:
                continue
            dx, dy = p1.at[a.defPlayerId, "x"] - p0.at[a.defPlayerId, "x"], p1.at[a.defPlayerId, "y"] - p0.at[a.defPlayerId, "y"]
            follow = (dx * ax + dy * ay) / (ax * ax + ay * ay)
            gap = np.hypot(p1.at[a.offPlayerId, "x"] - p1.at[a.defPlayerId, "x"], p1.at[a.offPlayerId, "y"] - p1.at[a.defPlayerId, "y"])
            moved += 1
            aband += int(follow < follow_max and gap > gap_min)
        if moved:
            rows.append({"chanceId": cid, "attaquants_mobiles": moved, "abandons": aband, "taux_abandon": aband / moved})
    r = pd.DataFrame(rows).set_index("chanceId")
    r["defense_detectee"] = np.select([r.taux_abandon >= 0.67, r.taux_abandon == 0], ["zone ?", "individuelle"], "mixte")
    return r


# --- offensive tactic of a chance ------------------------------------------------
OFFENSE_PRIORITY = ["poste bas", "isolation", "pick", "handoff", "écran sans ballon"]
OFFENSE_NAMES = {"poste bas": "poste bas", "isolation": "isolation", "pick": "pick-and-roll",
                 "handoff": "handoff", "écran sans ballon": "écrans sans ballon (passe + écran)"}


def offensive_tactic(actions):
    """Per chance: the last named action the offence ran (post-up, isolation, pick,
    hand-off, off-ball screen). Without any: 'circulation de balle' if >= 3 passes,
    otherwise 'attaque directe'."""
    named = actions[actions.action.isin(OFFENSE_PRIORITY)].sort_values("frame")
    last = named.groupby("chanceId").action.last().map(OFFENSE_NAMES)
    passes = actions[actions.action == "passe"].groupby("chanceId").size()
    chances = actions.chanceId.unique()
    out = pd.Series(index=chances, dtype=object)
    out.loc[last.index] = last
    rest = out.isna()
    out[rest] = np.where(passes.reindex(out.index[rest]).fillna(0) >= 3, "circulation de balle", "attaque directe")
    return out.rename("tactique_offensive")


# --- coach-calibrated zone detector ----------------------------------------------
# The abandonment signal did not match a coach's blind labels (52 % agreement).
# Two signals did (notebook 07): defenders stand farther from their assigned man in
# zone, and their assignment changes more often. They are computed here for every
# chance and turned into P(zone) by a logistic model fitted on the coach's labels.
ZONE_FEATURES = ["dist_def_joueur", "chg_matchups_10s"]


def zone_features(pos, chances):
    """Per chance: mean distance defender -> assigned man (ft), SkillCorner matchup
    changes per 10 s, and how much defenders' steps follow their man's steps."""
    from .data import canonical_ids
    alias = canonical_ids()
    mu = load_table("matchups")
    for c in ("defPlayerId", "offPlayerId"):
        mu[c] = mu[c].map(lambda p: alias.get(p, p))
    mu = mu[mu.chanceId.isin(chances.id)]
    d = pos[pos.side == "def"][["chanceId", "frameIdx", "playerId", "x", "y"]].rename(columns={"playerId": "defPlayerId"})
    o = pos[pos.side == "off"][["chanceId", "frameIdx", "playerId", "x", "y"]].rename(
        columns={"playerId": "offPlayerId", "x": "ox", "y": "oy"})
    for t in (d, o):
        t.sort_values("frameIdx", inplace=True)
    d[["vx", "vy"]] = d.groupby(["chanceId", "defPlayerId"])[["x", "y"]].diff()
    o[["ovx", "ovy"]] = o.groupby(["chanceId", "offPlayerId"])[["ox", "oy"]].diff()
    a = d.merge(mu[["chanceId", "defPlayerId", "offPlayerId", "startFrame", "endFrame"]], on=["chanceId", "defPlayerId"])
    a = a[(a.frameIdx >= a.startFrame) & (a.frameIdx <= a.endFrame)].drop_duplicates(["chanceId", "frameIdx", "defPlayerId"])
    a = a.merge(o, on=["chanceId", "frameIdx", "offPlayerId"])
    a["dist"] = np.hypot(a.x - a.ox, a.y - a.oy)
    a["dot"] = a.vx * a.ovx + a.vy * a.ovy
    a["nd"], a["no"] = a.vx ** 2 + a.vy ** 2, a.ovx ** 2 + a.ovy ** 2
    g = a.groupby("chanceId")
    follow = g.dot.sum() / np.sqrt(g.nd.sum() * g.no.sum() + 1e-9)
    ms = mu.sort_values(["chanceId", "defPlayerId", "startFrame"])
    prev = ms.groupby(["chanceId", "defPlayerId"]).offPlayerId.shift()
    changes = (prev.notna() & (prev != ms.offPlayerId)).groupby(ms.chanceId).sum()
    dur = chances.set_index("id").eval("(end - start) / 25").clip(lower=1)
    return pd.DataFrame({"dist_def_joueur": g.dist.mean(), "chg_matchups_10s": changes.reindex(g.dist.mean().index).fillna(0)
                         / dur.reindex(g.dist.mean().index) * 10, "suivi_vitesse": follow})


def screen_switches():
    """Per chance: number of screens (pick, hand-off, off-ball) on which SkillCorner saw a switch."""
    parts = []
    for table, cols in [("picks", ["bhrDefType", "scrDefType"]), ("handoffs", ["receiverDefType", "setterDefType"]),
                        ("off_ball_screens", ["cutterDefType", "screenerDefType"])]:
        d = load_table(table)
        sw = (d[cols] == "switch").any(axis=1)
        parts.append(d.loc[sw, ["chanceId", "frame"]])
    s = pd.concat(parts)
    return s.groupby("chanceId").size().rename("switchs_ecran")


def fit_zone_model(features, labels):
    """Logistic P(zone) on ZONE_FEATURES, fitted on coach labels (1 = zone)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0)).fit(features[ZONE_FEATURES], labels)


def propose_defense(row, p_zone_switch=0.75, p_zone=0.6):
    """Suggested label + the reasons behind it, for the coach to confirm or correct."""
    sw = int(row.get("switchs_ecran", 0) or 0)
    if sw and row.p_zone < p_zone_switch:
        lab = "Individuelle avec switchs"
    elif row.p_zone >= (p_zone_switch if sw else p_zone):
        lab = "Zone"
    else:
        lab = "Individuelle"
    why = (f"défenseurs à {row.dist_def_joueur:.1f} ft de leur joueur (individuelle ≈ 7,3 · zone ≈ 8,9) ; "
           f"{row.chg_matchups_10s:.1f} changements de joueur / 10 s (indiv ≈ 1,3 · zone ≈ 3,3) ; "
           f"{sw} switch(s) sur écran ; P(zone) = {row.p_zone:.0%}")
    return lab, why
