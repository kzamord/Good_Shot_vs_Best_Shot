"""Live option values: at every instant of a play, what is each option of the ball
handler worth? Shoot now, keep the ball (continuation value), or pass to each teammate
(kinematic defence, turnover risk, free throws included).

Used to render the replay of the one-minute video: the court on the left, the options
panel on the right, both updating as the play unfolds.
"""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from . import features, model as xm, options
from .data import canonical_ids, load_rosters, load_table
from .tracking import FPS, extract_frames
from .turnovers import add_risk

OFF, DEF, BALL, INK, MUTED, GRAY = "#2a78d6", "#7b3fa0", "#f5b700", "#2b2a28", "#6b6a66", "#b4b2ac"
# defenders = numbered purple discs: attackers are coloured red -> blue by the value of their option, so the
# defence uses neither red nor blue (same code as notebook 05 and the app)
DIV = LinearSegmentedColormap.from_list("div", ["#b3261e", "#e66767", "#f0efec", "#5598e7", "#104281"])
NORM = TwoSlopeNorm(vcenter=1.0, vmin=0.4, vmax=1.6)


def _frames(game_id, start, end):
    fr = extract_frames(game_id, range(start - 10, end + 1))
    r = load_rosters([game_id])
    r["playerId"] = r.playerId.map(lambda q: canonical_ids().get(q, q))
    return fr.merge(r[["playerId", "teamId"]].drop_duplicates("playerId"), on="playerId", how="left")


def handler_timeline(chance_id, frames):
    """Ball handler at each frame (None while the ball is in the air)."""
    t = load_table("touches")
    t = t[t.chanceId == chance_id].sort_values("startFrame")
    alias = canonical_ids()
    out = pd.Series(index=frames, dtype=object)
    for r in t.itertuples():
        out[(out.index >= r.startFrame) & (out.index <= r.endFrame)] = alias.get(r.playerId, r.playerId)
    return out


def option_timeline(shot, chance, sign, skill, bundle, foul, risk_model, continuation, start, end, step=2,
                    pass_speed=51.3, catch_time=0.8, release_value=None):
    """One row per (frame, offensive player): value of that option at that frame.

    `release_value`: value of the shot actually taken (e.g. SkillCorner shotQuality + free
    throws, as in notebook 02), used from the release frame on instead of our model."""
    fr = _frames(shot.gameId, start, end)
    frames = list(range(start, end + 1, step))
    hdl = handler_timeline(chance.name, frames).dropna()
    if hdl.empty:                       # very short chance (e.g. a putback) with no possession event: the shooter has the ball
        hdl = pd.Series(float(shot.shooterId), index=frames)
    pseudo = pd.DataFrame({"id": [f"f{f}" for f in hdl.index], "gameId": shot.gameId, "startFrame": hdl.index,
                           "period": shot.period, "offTeamId": shot.offTeamId, "defTeamId": shot.defTeamId,
                           "shooterId": hdl.values.astype(int)})
    signs = pd.DataFrame({"gameId": [shot.gameId], "period": [shot.period], "offTeamId": [shot.offTeamId], "sign": [sign]})
    pos = features.release_positions(pseudo, fr, signs)
    sc = pd.to_numeric(fr.groupby("frameIdx").shotClock.first(), errors="coerce").sort_index()
    # within the play the shot clock only goes down: a reset at the release (ball leaving the hand or
    # touching the rim) must not make the end of the play look like a fresh 24 s possession
    inside = sc.index >= start
    sc[inside] = sc[inside].cummin()
    fr = fr.copy()
    fr["shotClock"] = np.where(fr.frameIdx >= start, fr.frameIdx.map(sc), pd.to_numeric(fr.shotClock, errors="coerce"))
    gc = pd.to_numeric(fr.groupby("frameIdx").gameClock.first(), errors="coerce")
    clock = pd.DataFrame({"shotId": pseudo.id, "shotClock": pseudo.startFrame.map(sc).values})
    c = options.candidate_features(pos, skill, clock)
    c = add_risk(c, pos, risk_model)
    c = options.apply_kinematic(c, pos, skill, pass_speed, catch_time)
    c["xpts_brut"] = xm.predict_xpts(bundle, c, foul)
    c["valeur"] = np.where(c.role == "off", (1 - c.p_perte) * c.xpts_brut, c.xpts_brut)
    c.loc[(c.role == "off") & (c.distance > 28.5), "valeur"] = np.nan          # out of shooting range
    c["frame"] = c.shotId.str[1:].astype(int)
    if release_value is not None:
        at_release = (c.role == "shooter") & (c.playerId == shot.shooterId) & (c.frame >= shot.startFrame - step)
        c.loc[at_release, "valeur"] = release_value
    left = np.minimum(c.frame.map(sc), c.frame.map(gc)).fillna(24).clip(0, 24)
    c["garder"] = continuation.predict(left)
    return c[["frame", "playerId", "role", "valeur", "p_perte", "garder"]], fr


def animate_live(shot, chance, sign, timeline, fr, title, jerseys, names, step=2, path=None, formats=("gif", "mp4"),
                 defense_style="bubble", defense_color=DEF):
    """Court (left) + options panel (right), both following the play.

    defense_style: "bubble" (numbered discs in `defense_color`, default purple) or "cross" (black crosses)."""
    from mplbasketball import Court
    fr = fr.copy()
    fr["x"], fr["y"] = fr.x * sign, fr.y * sign
    frames = sorted(f for f in fr.frameIdx.unique() if (f - timeline.frame.min()) % step == 0 and f >= timeline.frame.min())
    tl = timeline.set_index("frame")

    fig = plt.figure(figsize=(11.5, 6.2))
    ax = fig.add_axes([0.00, 0.10, 0.50, 0.78])
    bx = fig.add_axes([0.53, 0.18, 0.30, 0.62])
    Court(court_type="fiba", origin="center", units="ft").draw(ax=ax, orientation="h", line_color=MUTED, pad=1)
    ax.set_xlim(-48, 2)
    bubble = defense_style == "bubble"
    dfn = (ax.scatter([], [], s=300, color=defense_color, edgecolor="white", linewidth=1.4, zorder=4) if bubble else
           ax.scatter([], [], s=260, marker="X", color="#1f1f1f", edgecolor="white", linewidth=1.2, zorder=4))
    dlabels = [ax.text(0, 0, "", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white", zorder=4.5)
               for _ in range(5)]
    off = ax.scatter([], [], s=330, c=[], cmap=DIV, norm=NORM, edgecolor=INK, linewidth=1.2, zorder=5)
    ring = ax.scatter([], [], s=650, facecolor="none", edgecolor=INK, linewidth=2.4, zorder=6)
    ball = ax.scatter([], [], s=150, color=BALL, edgecolor=INK, linewidth=1.6, zorder=8)
    labels = [ax.text(0, 0, "", ha="center", va="center", fontsize=8, fontweight="bold", color=INK, zorder=7)
              for _ in range(5)]
    vals = [ax.text(0, 0, "", ha="center", va="bottom", fontsize=8.5, color=INK, zorder=7) for _ in range(5)]
    clock = fig.text(0.02, 0.92, "", fontsize=10, color=MUTED)
    fig.text(0.02, 0.965, title, fontsize=12, color=INK, fontweight="bold")
    fig.text(0.02, 0.03, "Attackers coloured by the value of a pass to them (expected points, turnover risk included)" + chr(10) +
             "ball handler circled · " + ("defenders = numbered purple discs" if bubble else "defenders = black crosses")
             + " · ball in yellow · outlined bar = best option", fontsize=8.5, color=MUTED)
    rows_y = np.arange(6)[::-1]
    bars = bx.barh(rows_y, np.zeros(6), color=GRAY, height=0.65)
    btxt = [bx.text(0, y, "", va="center", fontsize=9, color=INK) for y in rows_y]
    bx.set_xlim(0, 1.9)
    bx.set_yticks(rows_y, [""] * 6)
    bx.axvline(1.0, color=GRAY, lw=0.8, ls=":")
    for s_ in ("top", "right", "left"):
        bx.spines[s_].set_visible(False)
    bx.tick_params(colors=MUTED, labelsize=9)
    bx.set_xlabel("expected points", color=MUTED, fontsize=9)
    head = bx.set_title("", loc="left", fontsize=11, color=INK, fontweight="bold")
    state = {"last": None}

    def update(i):
        f = frames[i]
        g = fr[fr.frameIdx == f]
        p = g[g.playerId != -1]
        o, d, b = p[p.teamId == shot.offTeamId], p[p.teamId == shot.defTeamId], g[g.playerId == -1]
        dfn.set_offsets(d[["x", "y"]].to_numpy() if len(d) else np.empty((0, 2)))
        for k, t in enumerate(dlabels):
            if bubble and k < len(d):
                r = d.iloc[k]
                j = r.get("jersey")
                t.set_position((r.x, r.y))
                t.set_text("" if j is None or j != j else str(j))
            else:
                t.set_text("")
        if len(b):
            ball.set_offsets(b[["x", "y"]].to_numpy())
        if f in tl.index:
            state["last"] = tl.loc[[f]]
        cur = state["last"]
        val = o.playerId.map(cur.set_index("playerId").valeur) if cur is not None else pd.Series(np.nan, index=o.index)
        off.set_offsets(o[["x", "y"]].to_numpy())
        off.set_array(np.nan_to_num(val.to_numpy(float), nan=1.0))
        h = cur[cur.role == "shooter"].playerId.iloc[0] if cur is not None and (cur.role == "shooter").any() else None
        hh = o[o.playerId == h]
        ring.set_offsets(hh[["x", "y"]].to_numpy() if len(hh) else np.empty((0, 2)))
        for k, (_, r) in enumerate(o.iterrows()):
            if k >= 5:
                break
            labels[k].set_position((r.x, r.y))
            labels[k].set_text(str(r.get("jersey", "")))
            v = val.loc[r.name]
            vals[k].set_position((r.x, r.y + 1.7))
            vals[k].set_text("" if v != v else f"{v:.2f}")
        sc, gcl = g.shotClock.iloc[0], g.gameClock.iloc[0]
        clock.set_text(f"Q{int(g.period.iloc[0])}"
                       + ("" if gcl is None or gcl != gcl else f" · {int(gcl // 60)}:{gcl % 60:04.1f}")
                       + ("" if sc is None or sc != sc else f" · shot clock {sc:4.1f}"))
        if cur is not None and h is not None:
            opts = [("Shoot (#%s)" % jerseys.get(h, "?"), cur[cur.role == "shooter"].valeur.iloc[0]),
                    ("Keep the ball", cur.garder.iloc[0])]
            mates = cur[cur.role == "off"].sort_values("valeur", ascending=False)
            opts += [(f"Pass → #{jerseys.get(pid, '?')}", v) for pid, v in zip(mates.playerId, mates.valeur)]
            opts = (opts + [("", np.nan)] * 6)[:6]
            best = np.nanmax([v for _, v in opts])
            for bar, t, (lab, v), y in zip(bars, btxt, opts, rows_y):
                bar.set_width(0 if v != v else v)
                bar.set_color(DIV(NORM(v)) if v == v else GRAY)
                bar.set_edgecolor(INK if v == best else "none")
                bar.set_linewidth(1.8)
                t.set_position((0.02 if v != v else v + 0.03, y))
                t.set_text("" if not lab else (f"{lab}  {v:.2f}" if v == v else f"{lab}  out of range"))
                t.set_fontweight("bold" if v == best else "normal")
            bx.set_yticks(rows_y, [""] * 6)
            who = names.get(h, "")
            head.set_text(f"{who}'s options" if who else "Ball handler's options")
        return [off, dfn, ring, ball, clock, *labels, *dlabels, *vals, *bars, *btxt]

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000 * step / FPS, blit=False)
    if path is not None:
        from pathlib import Path
        from .animate import save_gif, save_mp4
        path = Path(path)
        if "gif" in formats:
            save_gif(anim, path.with_suffix(".gif"), step=step)
        if "mp4" in formats:
            save_mp4(anim, path.with_suffix(".mp4"), step=step)  # avec lecture / pause
        plt.close(fig)
    return fig, anim
