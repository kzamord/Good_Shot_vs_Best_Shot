"""Static figures used by the app (and reusable in notebooks)."""
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

from . import court as C

INK, MUTED, GRAY, RED = "#2b2a28", "#6b6a66", "#b4b2ac", "#b3261e"
DIV = LinearSegmentedColormap.from_list("div", ["#b3261e", "#e66767", "#f0efec", "#5598e7", "#104281"])
NORM = TwoSlopeNorm(vcenter=1.0, vmin=0.4, vmax=1.6)


SEASON_ZONES = {"restricted_area": ("At the rim", 2), "paint_non_ra": ("Paint", 2), "mid_range": ("Mid-range", 2),
                "corner_3": ("Corner 3", 3), "above_break_3": ("Above-the-break 3", 3)}


def season_zone_table():
    """Season FG% and points per shot by zone, all ACB games (SkillCorner season aggregates)."""
    import pandas as pd
    from .paths import DATA_DIR
    agg = pd.read_csv(DATA_DIR / "aggregates" / "acb_shotsaggregates_20252026.csv")
    t = agg[agg.team_name != "total"]
    rows = [{"zone": lab, "value": v, "attempts": t[f"zone_{z}_attempts"].sum(), "makes": t[f"zone_{z}_mades"].sum()}
            for z, (lab, v) in SEASON_ZONES.items()]
    out = pd.DataFrame(rows).set_index("zone")
    out["fg_pct"] = out.makes / out.attempts
    out["points_per_shot"] = out.fg_pct * out.value
    return out


def popovich_dantoni(ax=None):
    """Shooting % (Popovich's view) vs points per shot (D'Antoni's view), by zone."""
    season = season_zone_table()
    if ax is None:
        _, ax = plt.subplots(figsize=(8.5, 5.2))
    p = np.linspace(0.25, 0.7, 50)
    ax.plot(p, 2 * p, color=GRAY, ls="--", lw=1)
    ax.plot(p, 3 * p, color=GRAY, ls="--", lw=1)
    ax.text(0.69, 1.40, "2-pt shot", color=MUTED, fontsize=9, ha="right", va="bottom")
    ax.text(0.47, 1.41, "3-pt shot", color=MUTED, fontsize=9, ha="right", va="bottom")
    for z, r in season.iterrows():
        ax.scatter(r.fg_pct, r.points_per_shot, s=r.attempts / 25, color="#2a78d6" if r.value == 3 else RED,
                   alpha=0.85, edgecolor="white", zorder=3)
        ax.annotate(f"{z}\n{r.fg_pct:.0%} · {r.points_per_shot:.2f} pt", (r.fg_pct, r.points_per_shot),
                    xytext=(9, -4), textcoords="offset points", fontsize=9, color=INK, va="top")
    ax.set(xlim=(0.25, 0.72), ylim=(0.6, 1.45), xlabel="make probability (Popovich's view) →",
           ylabel="points per shot (D'Antoni's view) →")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    n = int(season.attempts.sum())
    ax.set_title(f"What is a good shot? Liga ACB 2025-26, all games ({n:,} shots)", loc="left", color=INK,
                 fontweight="bold")
    return ax


DEF_COLOR = "#7b3fa0"     # defenders: numbered purple discs (attackers use the red -> blue value scale)

# dark "sports app" theme of the coach app
DARK = {"bg": "#111318", "line": "#4a505c", "text": "#e6e8eb", "muted": "#8a909c"}


def _jersey(jerseys, pid):
    j = (jerseys or {}).get(pid)
    return None if j is None or j != j else str(j)


def option_snapshot(options, defenders, names=None, ax=None, title=None, jerseys=None, dark=False):
    """Half court at release: the shooter and each teammate coloured by the value of the
    option (teammates drawn where they would catch and shoot), defenders as numbered
    purple discs, passing lanes dotted (red when the pass is risky or out of range).
    Players are identified by their jersey number only.

    options: rows of ShotValue.options for one shot; defenders: x, y of the defence."""
    th = DARK if dark else {"bg": "white", "line": MUTED, "text": INK, "muted": MUTED}
    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, 6.4))
    ax.figure.set_facecolor(th["bg"])
    ax.set_facecolor(th["bg"])
    C.draw_fiba(ax, line_color=th["line"])
    sh = options[options.role == "shooter"].iloc[0]
    mates = options[options.role == "off"]
    for _, r in mates.iterrows():
        risky = (r.p_perte >= 0.05) or not r.valid
        ax.plot([sh.y, r.y], [sh.x, r.x], ls=":", lw=1.6, color="#e5534b" if risky else th["muted"], zorder=2)
    ax.scatter(defenders.y, defenders.x, s=260, color=DEF_COLOR, edgecolor="white", linewidth=1.3, zorder=5,
               label="defender")
    for _, r in defenders.iterrows():
        j = _jersey(jerseys, r.playerId)
        if j is not None:
            ax.text(r.y, r.x, j, ha="center", va="center", fontsize=7.5, fontweight="bold", color="white", zorder=6)
    vals = np.where(options.valid, options.xpts, np.nan)
    shooter = (options.role == "shooter").to_numpy()
    sc = ax.scatter(options.y, options.x, c=np.nan_to_num(vals, nan=0.4), cmap=DIV, norm=NORM,
                    s=np.where(shooter, 520, 360), edgecolor=np.where(shooter, "#f5b700", th["text"]),
                    linewidth=np.where(shooter, 3.0, 1.0), zorder=4, label="attacker (colour = value)")
    for (_, r), v, is_sh in zip(options.iterrows(), vals, shooter):
        j = _jersey(jerseys, r.playerId) or "?"
        strong = v == v and abs(v - 1.0) > 0.3
        ax.text(r.y, r.x, j, ha="center", va="center", fontsize=9, fontweight="bold",
                color="white" if strong or v != v else INK, zorder=6)
        ax.annotate(("SHOT " if is_sh else "") + ("out of range" if v != v else f"{v:.2f}"), (r.y, r.x),
                    xytext=(0, 15), textcoords="offset points", ha="center", fontsize=9,
                    fontweight="bold" if is_sh else "normal", color=th["text"], zorder=7)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False, fontsize=8.5,
                    markerscale=0.6, labelcolor=th["muted"])
    leg.legend_handles[1].set_edgecolor("#f5b700")
    cb = ax.figure.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("expected points of the option", color=th["muted"])
    cb.ax.tick_params(colors=th["muted"])
    cb.outline.set_edgecolor(th["line"])
    if title:
        ax.set_title(title, fontsize=10.5, color=th["text"], loc="left")
    return ax


# label position (u, v) of each zone on the half court (hoop at the top)
_ZONE_LABEL = {"restricted_area": (0, 6.6), "paint_non_ra": (0, 14.5), "mid_range": (0, 23.0),
               "corner_3_left": (-23.1, 4.0), "corner_3_right": (23.1, 4.0), "wing_3_left": (-17.0, 26.5),
               "wing_3_right": (17.0, 26.5), "top_3": (0, 31.0)}


def zone_shotmap(zones, ax=None, color="#8c8cf7", dark=True, title=None):
    """Sofascore-style shot map: made/attempted per zone, the zone shaded by the team's FG%
    compared with the league in that zone (brighter = better than the league).

    zones: output of gamestats.zone_table (index = zone, columns made, att, diff)."""
    from matplotlib.colors import to_rgb
    th = DARK if dark else {"bg": "white", "line": MUTED, "text": INK, "muted": MUTED}
    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.figure.set_facecolor(th["bg"])
    ax.set_facecolor(th["bg"])
    u = np.linspace(-C.HALF_WID, C.HALF_WID, 400)
    v = np.linspace(0, C.HALF_LEN - 12, 280)
    U, V = np.meshgrid(u, v)
    Z = C.zone_of(U.ravel(), V.ravel()).reshape(U.shape)
    base, hi = np.array(to_rgb(th["bg"])), np.array(to_rgb(color))
    img = np.zeros(U.shape + (3,))
    for z in np.unique(Z):
        diff = zones["diff"].get(z, np.nan) if len(zones) else np.nan
        # -15 pts vs league -> darkest, +15 pts -> full team colour; no attempt -> neutral
        k = 0.12 if diff != diff else 0.2 + 0.7 * np.clip((diff + 0.15) / 0.30, 0, 1)
        img[Z == z] = base + k * (hi - base)
    edge = np.zeros(U.shape, bool)                       # thin gaps between zones
    edge[1:, :] |= Z[1:, :] != Z[:-1, :]
    edge[:, 1:] |= Z[:, 1:] != Z[:, :-1]
    img[edge] = base
    ax.imshow(img, extent=(-C.HALF_WID, C.HALF_WID, 0, C.HALF_LEN - 12), origin="lower", zorder=1,
              interpolation="nearest")
    C.draw_half_court(ax, color=th["bg"], lw=1.6)
    for z, (x, y) in _ZONE_LABEL.items():
        m, a = (int(zones.made.get(z, 0)), int(zones.att.get(z, 0))) if len(zones) else (0, 0)
        small = z.startswith("corner") or z == "restricted_area"
        ax.text(x, y, f"{m}/{a}", ha="center", va="center", fontsize=8 if small else 10, fontweight="bold",
                color=th["text"], zorder=6, rotation=90 if z.startswith("corner") else 0)
    if title:
        ax.set_title(title, color=th["text"], fontsize=10, loc="left")
    return ax
