"""Tracking extraction and orientation.

Tracking coordinates are NOT normalised like the event tables: teams swap ends
between periods, so a shot at the "negative x" hoop in the events can sit at
positive x in tracking. `orientation_signs` recovers, per game/period/offense,
the sign s such that (s*x, s*y) matches the event convention.
"""
import gzip
import json

import numpy as np
import pandas as pd

from .data import CACHE_DIR, DATA_DIR, canonical_ids, load_rosters

FPS = 25


def extract_frames(game_id, frame_ids):
    """Long table (one row per player or ball per frame) for the requested frames."""
    wanted = {int(f) for f in frame_ids}
    rows = []
    path = DATA_DIR / "matches" / str(game_id) / f"{game_id}_tracking_data.jsonl.gz"
    with gzip.open(path, "rt") as f:
        for line in f:
            # cheap pre-filter: every line starts with {"frameIdx": N,
            if int(line[13:line.index(",", 13)]) not in wanted:
                continue
            fr = json.loads(line)
            base = {"gameId": game_id, "frameIdx": fr["frameIdx"], "period": fr["period"],
                    "gameClock": fr["gameClock"], "shotClock": fr["shotClock"]}
            for side in ("homePlayers", "awayPlayers"):
                for p in fr[side]:
                    rows.append({**base, "playerId": p["playerId"], "jersey": p.get("jersey"),
                                 "x": p["xyz"][0], "y": p["xyz"][1],
                                 "speed": p["speed"], "isDetected": bool(p["isDetected"]),
                                 "predError": p["predError"]})
            if fr["ball"]:
                b = fr["ball"]
                rows.append({**base, "playerId": -1, "x": b["xyz"][0], "y": b["xyz"][1], "z": b["xyz"][2],
                             "speed": b["speed"], "isDetected": bool(b["isDetected"]),
                             "predError": b["predError"]})
    df = pd.DataFrame(rows, columns=None if rows else ["gameId", "frameIdx", "period", "gameClock", "shotClock", "playerId",
                                                        "jersey", "x", "y", "z", "speed", "isDetected", "predError"])
    alias = canonical_ids()
    df["playerId"] = df.playerId.map(lambda p: alias.get(p, p))
    return df


def frames_for_shots(shots, lags=(0, 5, 10), name="shot_frames"):
    """Frames at release and `lags` frames before, for every shot. Cached to parquet."""
    cache = CACHE_DIR / f"{name}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    parts = []
    for g, grp in shots.groupby("gameId"):
        wanted = {f - l for f in grp.startFrame for l in lags}
        parts.append(extract_frames(g, wanted))
        print(f"  game {g}: {len(wanted)} frames")
    out = pd.concat(parts, ignore_index=True)
    rosters = load_rosters()[["gameId", "playerId", "teamId"]]
    rosters["playerId"] = rosters.playerId.map(lambda p: canonical_ids().get(p, p))
    out = out.merge(rosters.drop_duplicates(["gameId", "playerId"]), on=["gameId", "playerId"], how="left")
    out.to_parquet(cache)
    return out


def orientation_signs(shots, frames):
    """Sign per (gameId, period, offTeamId): majority vote over shots whose shooter
    tracked position is closer to the event location under that sign."""
    rel = frames.merge(shots[["gameId", "startFrame", "shooterId", "offTeamId", "x", "y"]]
                       .rename(columns={"startFrame": "frameIdx", "shooterId": "playerId",
                                        "x": "ex", "y": "ey"}),
                       on=["gameId", "frameIdx", "playerId"])
    same = np.hypot(rel.x - rel.ex, rel.y - rel.ey)
    flip = np.hypot(rel.x + rel.ex, rel.y + rel.ey)
    rel["sign"] = np.where(same <= flip, 1, -1)
    signs = rel.groupby(["gameId", "period", "offTeamId"]).sign.agg(lambda s: 1 if s.mean() >= 0 else -1)
    return signs.rename("sign").reset_index()


def frames_for(events, frame_col, lags=(0, 5), name="event_frames"):
    """Frames at `frame_col` (and `lags` frames before) for any event table with a
    gameId column. Cached to parquet under `name`."""
    cache = CACHE_DIR / f"{name}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    parts = []
    for g, grp in events.groupby("gameId"):
        parts.append(extract_frames(g, {int(f) - l for f in grp[frame_col] for l in lags}))
    out = pd.concat(parts, ignore_index=True)
    rosters = load_rosters()[["gameId", "playerId", "teamId"]]
    rosters["playerId"] = rosters.playerId.map(lambda p: canonical_ids().get(p, p))
    out = out.merge(rosters.drop_duplicates(["gameId", "playerId"]), on=["gameId", "playerId"], how="left")
    out.to_parquet(cache)
    return out


def release_shot_clock(shots, frames, lags=(0, 5, 10)):
    """Shot clock at the release, robust to resets.

    The shot clock is sometimes reset to 24 at (or just before) the release frame, when
    the ball leaves the hand or touches the rim; read naively, a half-court shot then looks
    as if it was taken with 23.7 s left. Within a possession the clock only goes down, so
    the true value is the smallest of the clocks read 0, 5 and 10 frames before the release,
    each moved forward by the time elapsed since. NaN when the clock is missing."""
    c = frames.groupby(["gameId", "frameIdx"]).shotClock.first()
    c = pd.to_numeric(c, errors="coerce")
    out = []
    for lag in lags:
        key = pd.MultiIndex.from_arrays([shots.gameId, shots.startFrame - lag])
        out.append(c.reindex(key).to_numpy() - lag / FPS)
    return pd.DataFrame(np.vstack(out).T, index=shots["id"].to_numpy()).min(axis=1).clip(lower=0)   # NaN-skipping min
