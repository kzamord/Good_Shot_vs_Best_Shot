"""Loaders for the SkillCorner ACB open data (events, rosters, season aggregates)."""
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from .paths import CACHE_DIR, DATA_DIR, HOME as PROJECT  # noqa: F401  (re-exported for older callers)

ZONES = ["restricted_area", "paint_non_ra", "mid_range", "corner_3_left", "corner_3_right",
         "wing_3_left", "wing_3_right", "top_3"]


def game_ids():
    if not (DATA_DIR / "matches").is_dir():
        raise FileNotFoundError(f"SkillCorner data not found in {DATA_DIR}. Run `shotvalue download` first "
                                "(or set SKILLCORNER_BASKET_DATA to an existing opendata-basketball/data folder).")
    return sorted(int(p.name) for p in (DATA_DIR / "matches").iterdir() if p.is_dir())


@lru_cache(maxsize=None)
def _events(game_id):
    path = DATA_DIR / "matches" / str(game_id) / f"{game_id}_dynamic_events.json"
    return json.loads(path.read_text(encoding="utf-8"))


def load_table(name, games=None):
    """One Dynamic Events table (shots, closeouts, drives, ...) across games."""
    frames = [pd.DataFrame(_events(g)[name]) for g in (games or game_ids())]
    return pd.concat(frames, ignore_index=True)


def load_rosters(games=None):
    """playerId -> teamId, name, home/away side, per game."""
    rows = []
    for g in games or game_ids():
        gd = json.loads((DATA_DIR / "matches" / str(g) / f"{g}_game_data.json").read_text(encoding="utf-8"))
        for side in ("homeTeam", "awayTeam"):
            for p in gd[side]["players"]:
                rows.append({"gameId": g, "playerId": p["playerId"], "teamId": gd[side]["teamId"],
                             "teamName": gd[side]["teamName"], "side": side[:4],
                             "name": f"{p['firstName']} {p['lastName']}".strip(), "jersey": p.get("jersey")})
    return pd.DataFrame(rows)


def canonical_ids():
    a = pd.read_csv(DATA_DIR / "player_id_aliases.csv")
    return dict(zip(a.player_id, a.canonical_player_id))


def load_shots(games=None):
    """Shots with a valid location, plus zone and plot coordinates.

    Fouled misses are kept but flagged: they are free-throw trips, not FG attempts.
    """
    from . import court as C
    s = load_table("shots", games)
    s = s[s.location.map(lambda l: isinstance(l, list) and len(l) == 2)].copy()
    xy = np.vstack(s.location.values)
    s["x"], s["y"] = xy[:, 0], xy[:, 1]
    s["u"], s["v"] = C.to_uv(s.x, s.y)
    s["zone"] = C.zone_of(s.u, s.v)
    s["value"] = np.where(s.three, 3, 2)
    s["fouled_miss"] = s.fouled & ~s.outcome
    s["shooterId"] = s.shooterId.map(lambda p: canonical_ids().get(p, p))
    return s.reset_index(drop=True)


@lru_cache(maxsize=None)
def _tracked_attempts():
    """Field-goal attempts / makes per (shooter, zone) in the tracked games (fouled misses
    are free-throw trips, not FG attempts, as in the season aggregates)."""
    s = load_shots()
    s = s[~s.fouled_miss]
    return s.groupby(["shooterId", "zone"]).agg(att=("id", "size"), mad=("outcome", "sum"))


def season_zone_skill(prior_attempts=30, rare_threshold=20, exclude_tracked=True):
    """Season FG% per player and zone, shrunk toward a prior.

    Empirical-Bayes style: (makes + k * prior) / (attempts + k). The prior is the
    pooled FG% of *rare* shooters from that zone (< `rare_threshold` attempts), not
    the league average: a centre with 2 threes all season should not be rated as
    an average three-point shooter.

    The season aggregates (327 games) include the 10 tracked games. With
    `exclude_tracked` (default) their attempts are subtracted, so a player's skill
    never contains the very shots we evaluate (otherwise a shooter who missed in our
    games looks "weak" partly *because* he missed: a leak that inflates any
    shooter-skill effect about threefold).
    """
    agg = pd.read_csv(DATA_DIR / "aggregates" / "acb_shotsaggregates_20252026.csv")
    agg["player_id"] = agg.player_id.map(lambda p: canonical_ids().get(p, p))
    per_team = agg[agg.team_name != "total"]
    tracked = _tracked_attempts() if exclude_tracked else None
    rows = []
    for z in ZONES:
        att, mad = f"zone_{z}_attempts", f"zone_{z}_mades"
        g = per_team.groupby("player_id")[[att, mad]].sum()
        if tracked is not None:
            t = tracked.xs(z, level="zone") if z in tracked.index.get_level_values("zone") else None
            if t is not None:
                g[att] = (g[att] - t.att.reindex(g.index).fillna(0)).clip(lower=0)
                g[mad] = (g[mad] - t.mad.reindex(g.index).fillna(0)).clip(lower=0).clip(upper=g[att])
        league = g[mad].sum() / g[att].sum()
        rare = g[g[att] < rare_threshold]
        prior = rare[mad].sum() / max(rare[att].sum(), 1)
        fg = (g[mad] + prior_attempts * prior) / (g[att] + prior_attempts)
        rows.append(pd.DataFrame({"playerId": g.index, "zone": z, "zone_attempts": g[att].values,
                                  "shooter_zone_fg": fg.values, "league_zone_fg": league,
                                  "rare_prior_fg": prior}))
    return pd.concat(rows, ignore_index=True)
