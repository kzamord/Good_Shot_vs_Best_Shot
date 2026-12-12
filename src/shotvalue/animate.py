"""Replay a play from the tracking data as a matplotlib animation (GIF).

Full FIBA court (mplbasketball, horizontal); coordinates are flipped to the event
convention so the offense always attacks the left hoop.
"""
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from .data import load_rosters
from .tracking import FPS, extract_frames

OFF, DEF, BALL, INK = "#2a78d6", "#e34948", "#f5b700", "#2b2a28"   # yellow ball, distinct from the red defence


def play_frames(game_id, start_frame, end_frame, step=2):
    fr = extract_frames(game_id, range(start_frame, end_frame + 1, step))
    from .data import canonical_ids
    teams = load_rosters([game_id])[["playerId", "teamId"]]
    teams["playerId"] = teams.playerId.map(lambda q: canonical_ids().get(q, q))   # same ids as the tracking
    return fr.merge(teams.drop_duplicates("playerId"), on="playerId", how="left")


def animate_play(fr, off_team_id, sign, events=None, title="", shooter_id=None, step=2):
    """fr: output of play_frames. events: list of (frame, label) shown as captions.
    sign: +1/-1 orientation (see tracking.orientation_signs)."""
    from mplbasketball import Court

    fr = fr.copy()
    fr["x"], fr["y"] = fr.x * sign, fr.y * sign
    frames = sorted(fr.frameIdx.unique())
    events = sorted(events or [])

    # zoom on the part of the court where the play happens (always keep the attacking hoop)
    x_right = max(2.0, fr[fr.playerId != -1].x.max() + 4)
    fig, ax = plt.subplots(figsize=(max(7.5, 10 * (x_right + 49) / 98 + 1.5), 5.8))
    Court(court_type="fiba", origin="center", units="ft").draw(ax=ax, orientation="h", line_color="#6b6a66", pad=2)
    off = ax.scatter([], [], s=260, color=OFF, edgecolor="white", linewidth=1.5, zorder=4)
    dfn = ax.scatter([], [], s=260, color=DEF, edgecolor="white", linewidth=1.5, zorder=4)
    ball = ax.scatter([], [], s=90, color=BALL, edgecolor=INK, linewidth=1, zorder=6)
    ring = ax.scatter([], [], s=520, facecolor="none", edgecolor=INK, linewidth=2.2, zorder=5)
    labels = [ax.text(0, 0, "", ha="center", va="center", fontsize=7.5, color="white", fontweight="bold", zorder=7)
              for _ in range(10)]
    clock = ax.text(0.01, 1.02, "", transform=ax.transAxes, fontsize=10, color=INK)
    # current action in a box inside the court (top right) so it never collides with the clock line
    caption = ax.text(0.98, 0.97, "", transform=ax.transAxes, fontsize=10.5, color=INK, ha="right", va="top",
                      fontweight="bold", zorder=8,
                      bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#b4b2ac", alpha=0.9))
    ax.set_title(title, fontsize=11, color=INK, loc="left", pad=22)
    for col, lab in [(OFF, "offense"), (DEF, "defense"), (BALL, "ball (grows when it rises)")]:
        ax.scatter([], [], s=70, color=col, label=lab)
    ax.scatter([], [], s=70, facecolor="none", edgecolor="#6b6a66", linewidth=1.5, label="off camera (estimated)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=False, fontsize=9)
    ax.set_xlim(-49, x_right)

    def update(i):
        f = fr[fr.frameIdx == frames[i]]
        p = f[f.playerId != -1]
        o, d, b = p[p.teamId == off_team_id], p[p.teamId != off_team_id], f[f.playerId == -1]
        # players off camera (extrapolated by SkillCorner) are drawn hollow: "ghosts"
        for sc, team, col in ((off, o, OFF), (dfn, d, DEF)):
            sc.set_offsets(team[["x", "y"]].to_numpy() if len(team) else np.empty((0, 2)))
            seen = team.isDetected.to_numpy(bool) if len(team) else np.array([], bool)
            sc.set_facecolors([col if v else "none" for v in seen])
            sc.set_edgecolors(["white" if v else col for v in seen])
        if len(b):
            ball.set_offsets(b[["x", "y"]].to_numpy())
            ball.set_sizes([60 + 12 * max(b.z.iloc[0], 0)])
        sh = o[o.playerId == shooter_id]
        ring.set_offsets(sh[["x", "y"]].to_numpy() if len(sh) else np.empty((0, 2)))
        roster = fr[fr.frameIdx == frames[i]]
        for lab, (_, r) in zip(labels, p.iterrows()):
            lab.set_position((r.x, r.y))
            j = r.get("jersey")
            lab.set_text("" if j is None or j != j else str(j))
            lab.set_color("white" if r.isDetected else (OFF if r.teamId == off_team_id else DEF))
        for lab in labels[len(p):]:
            lab.set_text("")
        r0 = roster.iloc[0]
        sc = "" if r0.shotClock is None or r0.shotClock != r0.shotClock else f" · shot clock {r0.shotClock:4.1f}"
        gc = "" if r0.gameClock is None or r0.gameClock != r0.gameClock else f" · {int(r0.gameClock // 60)}:{r0.gameClock % 60:04.1f}"
        clock.set_text(f"Q{int(r0.period)}{gc}{sc}")
        past = [lab for fidx, lab in events if fidx <= frames[i]]
        caption.set_text(past[-1] if past else "")
        caption.set_visible(bool(past))
        return [off, dfn, ball, ring, clock, caption, *labels]

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000 * step / FPS, blit=False)
    return fig, anim


def save_gif(anim, path, step=2):
    from pathlib import Path
    from .io import replace_with_retry
    path = Path(path)
    tmp = path.with_name(f".{path.stem}.tmp.gif")
    anim.save(tmp, writer=PillowWriter(fps=FPS / step))
    return replace_with_retry(tmp, path)


def save_mp4(anim, path, step=2, dpi=120):
    """MP4 (H.264) with the usual player controls (play/pause, seek). Encoder from imageio-ffmpeg."""
    import matplotlib
    from pathlib import Path
    import imageio_ffmpeg
    from matplotlib.animation import FFMpegWriter
    from .io import replace_with_retry
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    path = Path(path)
    tmp = path.with_name(f".{path.stem}.tmp.mp4")
    # H.264 needs even width/height: pad by one pixel when the zoomed figure has an odd size
    writer = FFMpegWriter(fps=FPS / step, codec="libx264", bitrate=3000,
                          extra_args=["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p"])
    anim.save(tmp, writer=writer, dpi=dpi)
    return replace_with_retry(tmp, path)


def replay_window(game_id, start, end, off_team_id, sign, events, title, path, shooter_id=None, step=2,
                  refaire=False, formats=("gif", "mp4")):
    """Replay any stretch of play [start, end] (frames) to a GIF; skipped if it already exists."""
    from pathlib import Path
    path = Path(path)
    if all(path.with_suffix("." + f).exists() for f in formats) and not refaire:
        return path
    fr = play_frames(game_id, int(start), int(end), step=step)
    fig, anim = animate_play(fr, off_team_id, sign, events, title, shooter_id=shooter_id, step=step)
    if "gif" in formats:
        save_gif(anim, path.with_suffix(".gif"), step=step)
    if "mp4" in formats:
        save_mp4(anim, path.with_suffix(".mp4"), step=step)      # with play / pause
    plt.close(fig)
    return path


def write_gallery(items, out_dir, title, intro, lang="en"):
    """Static HTML page showing GIFs side by side. items: dicts with gif, heading, lines (list of str)."""
    import html
    from pathlib import Path
    from .io import replace_with_retry
    def media(it):
        if it.get("video"):          # MP4: play / pause / seek
            return (f'<video src="{html.escape(it["video"])}" controls loop muted playsinline preload="metadata" '
                    f'aria-label="{html.escape(it["heading"])}"></video>')
        return f'<img src="{html.escape(it["gif"])}" alt="{html.escape(it["heading"])}" loading="lazy">'
    cards = "".join(
        f'<figure>{media(it)}<figcaption>'
        f'<b>{html.escape(it["heading"])}</b><br>' + "<br>".join(f"<span>{html.escape(l)}</span>" for l in it["lines"])
        + "</figcaption></figure>" for it in items)
    page = (f'<!doctype html><html lang="{html.escape(lang)}"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{html.escape(title)}</title><style>'
            'body{font-family:system-ui,sans-serif;background:#fcfcfb;color:#2b2a28;margin:16px}'
            'h1{font-size:20px}p{color:#6b6a66;max-width:70ch}'
            'main{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,440px),1fr));gap:16px}'
            'figure{margin:0;background:#fff;border:1px solid #e4e2dd;border-radius:8px;padding:8px}'
            'img,video{width:100%;height:auto}figcaption{font-size:13px;line-height:1.5}span{color:#6b6a66}'
            f'</style></head><body><h1>{html.escape(title)}</h1><p>{html.escape(intro)}</p>'
            f'<main>{cards}</main></body></html>')
    out = Path(out_dir) / "index.html"
    tmp = out.with_name(".index.tmp.html")
    tmp.write_text(page, encoding="utf-8")
    return replace_with_retry(tmp, out)
