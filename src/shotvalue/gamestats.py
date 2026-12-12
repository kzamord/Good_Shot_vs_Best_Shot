"""Game-level summaries for the app's match overview: final and quarter scores, team
comparison (shooting and decisions), possession-by-possession flow."""
import json

import numpy as np
import pandas as pd

from . import paths
from .data import load_table


def game_info(game_id):
    """Teams, final score and date from SkillCorner's matches.json."""
    m = json.loads((paths.DATA_DIR / "matches.json").read_text(encoding="utf-8"))
    g = next(x for x in m if x["id"] == int(game_id))
    return {"home": g["home_team"]["name"], "away": g["away_team"]["name"], "home_id": g["home_team"]["id"],
            "away_id": g["away_team"]["id"], "home_score": g["home_score"], "away_score": g["away_score"],
            "date": g["date_time"][:10], "competition": f"{g['competition_name']} {g['season']}"}


def quarter_scores(game_id, info=None):
    """Points per period for home and away (from the score at the start of each period)."""
    info = info or game_info(game_id)
    ch = load_table("chances", [int(game_id)]).sort_values("startFrame")
    start = ch.groupby("period")[["homeStartScore", "awayStartScore"]].first()
    end = start.shift(-1)
    end.iloc[-1] = [info["home_score"], info["away_score"]]
    q = (end - start).astype(int)
    q.index = [f"Q{p}" if p <= 4 else f"OT{p - 4}" for p in q.index]
    return q.rename(columns={"homeStartScore": "home", "awayStartScore": "away"})


def _elapsed(period, clock):
    """Seconds since tip-off (10-min quarters, 5-min overtimes)."""
    period, clock = np.asarray(period), np.asarray(clock, float)
    length = np.where(period <= 4, 600, 300)
    before = (np.minimum(period, 4) - 1) * 600 + np.maximum(period - 4, 0) * 300
    return before + length - clock


def flow(idx, info):
    """One row per chance: time (minutes since tip-off), side, expected and actual points
    (for the game-flow chart)."""
    ch = load_table("chances", [int(idx.gameId.iloc[0])]).set_index("id")
    t = idx.copy()
    t["t"] = _elapsed(t.period, ch.startGameClock.reindex(t.chanceId).to_numpy()) / 60
    t["side"] = np.where(t.Offense == info["home"], "home", "away")
    return t[["#", "t", "side", "Offense", "Expected points", "Points", "Outcome", "Player", "Key action"]]


def team_stats(game_id, idx, decisions, shots, info=None):
    """Home vs away comparison. Returns rows (label, home, away, home_num, away_num, better)
    where `better` is "high", "low" or "none" (which side to highlight)."""
    info = info or game_info(game_id)
    rows = []
    sides = {"home": info["home"], "away": info["away"]}
    ids = {"home": info["home_id"], "away": info["away_id"]}
    per = {}
    for side, name in sides.items():
        c = idx[idx.Offense == name]
        s = shots[(shots.gameId == int(game_id)) & (shots.offTeamId == ids[side]) & ~shots.fouled_miss]
        d = decisions[(decisions.gameId == int(game_id)) & (decisions.offTeamId == ids[side])]
        flagged = d.better_pass | d.too_early
        alt = np.fmax(d.best_pass.fillna(0), d.keep_value.fillna(0))
        per[side] = {
            "chances": len(c),
            "ppc": c.Points.sum() / max(len(c), 1),
            "xpts": c["Expected points"].sum(),
            "fg": (int(s.outcome.sum()), len(s)),
            "three": (int(s[s.three].outcome.sum()), int(s.three.sum())),
            "shot_value": d.xpts_taken.mean(),
            "good": (~flagged).mean() if len(d) else np.nan,
            "excellent": int((d.gap >= 0.4).sum()),
            "missed": int(d.better_pass.sum()),
            "early": int(d.too_early.sum()),
            "left": float((alt - d.xpts_taken)[flagged].sum()),
            "tov": int(c.Outcome.str.startswith("turnover").sum()),
            "transition": int((c.Context == "transition").sum()),
            "second": int((c.Context == "offensive rebound").sum()),
        }
    h, a = per["home"], per["away"]

    def add(label, key, fmt, better="high", num=None):
        hv, av = h[key], a[key]
        hn, an = (num(hv), num(av)) if num else (hv, av)
        rows.append({"label": label, "home": fmt(hv), "away": fmt(av), "home_num": hn, "away_num": an, "better": better})

    pct = lambda ma: f"{ma[0]}/{ma[1]} ({ma[0] / ma[1]:.0%})" if ma[1] else "0/0"   # noqa: E731
    rate = lambda ma: ma[0] / ma[1] if ma[1] else 0                                   # noqa: E731
    add("Possessions", "chances", str, better="none")
    add("Points per possession", "ppc", lambda v: f"{v:.2f}")
    add("Expected points (xPts)", "xpts", lambda v: f"{v:.1f}")
    add("Field goals", "fg", pct, num=rate)
    add("Three pointers", "three", pct, num=rate)
    add("Shot value (xPts per shot)", "shot_value", lambda v: f"{v:.2f}")
    add("Good shot decisions", "good", lambda v: f"{v:.0%}")
    add("Excellent choices", "excellent", str)
    add("Better pass missed", "missed", str, better="low")
    add("Shots taken too early", "early", str, better="low")
    add("xPts left on the table", "left", lambda v: f"{v:.1f}", better="low")
    add("Turnovers", "tov", str, better="low")
    add("Transition possessions", "transition", str)
    add("Second chances", "second", str)
    return pd.DataFrame(rows), per


def zone_table(game_id, team_id, shots, league_fg):
    """Made / attempted field goals per zone for one team, and the gap to the league FG%."""
    s = shots[(shots.gameId == int(game_id)) & (shots.offTeamId == team_id) & ~shots.fouled_miss]
    z = s.groupby("zone").outcome.agg(made="sum", att="size")
    z["fg"] = z.made / z.att
    z["league"] = pd.Series(league_fg).reindex(z.index)
    z["diff"] = z.fg - z.league
    return z
