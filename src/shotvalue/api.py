"""High-level API.

    from shotvalue import ShotValue
    sv = ShotValue()                       # loads data + models (trains them on first use)
    sv.decisions.head()                    # one row per shot: taken vs best pass vs keeping the ball
    sv.shot_options("shot-114243-4-142")   # every option at release
    sv.replay("shot-114243-4-142", "clip.mp4")   # live replay with option values
    sv.match_index(114243)                 # every chance of a game, numbered, with verdicts
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, live, options, paths, pipeline, report, sequences as sq, tracking

_OPTION_COLS = ["shotId", "playerId", "role", "x", "y", "zone", "distance", "d1", "xfg", "p_perte", "xpts", "p_score",
                "valid"]


class ShotValue:
    def __init__(self, build_if_missing=True, verbose=True):
        dec_path, opt_path = paths.CACHE_DIR / "shot_decisions.parquet", paths.CACHE_DIR / "shot_options.parquet"
        models_ok = all((paths.MODELS_DIR / f).exists()
                        for f in (pipeline.XFG_FILE, pipeline.FOUL_FILE, pipeline.TURNOVER_FILE))
        if not (models_ok and dec_path.exists() and opt_path.exists()):
            if not build_if_missing:
                raise FileNotFoundError("models / decisions missing: run `shotvalue build` first")
            pipeline.build(verbose=verbose)
        self.xfg, self.foul, self.risk = pipeline.load_models()
        self.decisions = pd.read_parquet(dec_path)
        self.options = pd.read_parquet(opt_path)
        self.shots = data.load_shots()
        self.frames = tracking.frames_for_shots(self.shots)
        self.signs = tracking.orientation_signs(self.shots, self.frames)
        self._pos = None
        self.skill = data.season_zone_skill()
        self.continuation, _ = options.continuation_curve(sq.chance_outcomes(self.shots).points_attendus)
        r = data.load_rosters()
        r["playerId"] = r.playerId.map(lambda q: data.canonical_ids().get(q, q))
        self.names = r.drop_duplicates("playerId").set_index("playerId").name.to_dict()
        self.teams = r.drop_duplicates("teamId").set_index("teamId").teamName.to_dict()
        self.jerseys = r.drop_duplicates("playerId").set_index("playerId").jersey.to_dict()

    # ------------------------------------------------------------------------------------
    def _options(self, shot_id):
        """Options of one shot; the shot actually taken gets its official value (the one of the verdict)."""
        o = self.options[self.options.shotId == shot_id].copy()
        if shot_id in self.decisions.index:
            d = self.decisions.loc[shot_id]
            o.loc[o.role == "shooter", "xpts"] = d.xpts_taken
            if "xfg_taken" in d:
                o.loc[o.role == "shooter", "xfg"] = d.xfg_taken
        return o

    def shot_options(self, shot_id):
        """Options of the ball handler at release, best first (value in expected points)."""
        o = self._options(shot_id)[_OPTION_COLS].copy()
        if o.empty:
            raise KeyError(shot_id)
        o.insert(1, "player", o.playerId.map(self.names))
        o["option"] = np.where(o.role == "shooter", "shoot", "pass")
        keep = self.decisions.keep_value.get(shot_id, np.nan)
        o = pd.concat([o, pd.DataFrame([{"shotId": shot_id, "option": "keep the ball", "xpts": keep, "valid": True}])],
                      ignore_index=True)
        return o[o.valid].sort_values("xpts", ascending=False).reset_index(drop=True)

    @property
    def positions(self):
        """Every player at release (and a few frames before), oriented like the events."""
        if self._pos is None:
            from . import features
            self._pos = features.release_positions(self.shots, self.frames, self.signs)
        return self._pos

    def snapshot(self, shot_id, ax=None, dark=False):
        """Half court at release with the value of every option (matplotlib Axes)."""
        from . import plots
        o = self._options(shot_id)
        p = self.positions
        d = p[(p.shotId == shot_id) & (p.lag == 0) & (p.role == "def")]
        return plots.option_snapshot(o, d, self.names, ax=ax, jerseys=self.jerseys, dark=dark)

    def verdict(self, shot_id):
        d = self.decisions.loc[shot_id]
        if d.better_pass:
            out = (f"better pass: {self.names.get(d.best_pass_player, '?')} was worth {d.best_pass:.2f} "
                   f"vs {d.xpts_taken:.2f} for the shot")
            if d.too_early:
                out += f" · too early too: keeping the ball was worth {d.keep_value:.2f}"
            return out
        if d.too_early:
            return f"too early: keeping the ball was worth {d.keep_value:.2f} vs {d.xpts_taken:.2f}"
        return f"good choice: the shot ({d.xpts_taken:.2f}) was the best option"

    def replay(self, shot_id, path, seconds_before=8, formats=("mp4",)):
        """Live replay (court + options panel) of the play ending with `shot_id`."""
        s = self.shots.set_index("id").loc[shot_id]
        c = data.load_table("chances", [int(s.gameId)]).set_index("id").loc[s.chanceId]
        sg = self.signs[(self.signs.gameId == s.gameId) & (self.signs.period == s.period)
                        & (self.signs.offTeamId == s.offTeamId)].sign
        sign = int(sg.iloc[0]) if len(sg) else 1
        start, end = int(max(c.startFrame, s.startFrame - seconds_before * tracking.FPS)), int(s.startFrame + 12)
        rv = self.decisions.xpts_taken_sk.get(shot_id)
        tl, fr = live.option_timeline(s, c, sign, self.skill, self.xfg, self.foul, self.risk["model"], self.continuation,
                                      start, end, release_value=None if rv is None or rv != rv else float(rv))
        jerseys = fr.drop_duplicates("playerId").set_index("playerId").jersey.to_dict()
        title = f"{self.names.get(s.shooterId, '?')} · {s.complexShotType} {'made' if s.outcome else 'missed'}"
        if shot_id in self.decisions.index:
            title += f" · {self.verdict(shot_id)}"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        live.animate_live(s, c, sign, tl, fr, title, jerseys, self.names, path=path, formats=formats)
        return path

    def match_index(self, game_id, key_gap=0.3):
        """Every chance of the game, in order, with build-up, defence, outcome and verdict.
        Game info (teams) is in `index.attrs`."""
        idx, meta = report.match_index(int(game_id), self.shots, self.decisions, key_gap=key_gap)
        idx.attrs.update(meta)
        return idx
