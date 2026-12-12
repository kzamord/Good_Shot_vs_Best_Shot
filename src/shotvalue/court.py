"""FIBA half-court drawing and geometry in SkillCorner coordinates.

SkillCorner: feet, origin at centre court, attacking hoop at negative x,
attacker's left = positive y. For plotting we use a half-court frame viewed from
behind the shooter, hoop at the top:
    u = -y          (attacker's left on the viewer's left)
    v = x + 45.93   (distance from the baseline)
"""
import numpy as np
from matplotlib.patches import Arc, Circle, Rectangle

HALF_LEN, HALF_WID = 45.93, 24.61      # 28 m x 15 m
HOOP_X = -40.75                         # fitted from shots.distance, matches FIBA 1.575 m
HOOP_V = HOOP_X + HALF_LEN              # 5.18 ft from baseline
THREE_R, CORNER_Y = 22.15, 21.65        # 6.75 m arc, 0.9 m from sideline
CORNER_V = HOOP_V + np.sqrt(THREE_R**2 - CORNER_Y**2)
KEY_HALF_W, KEY_LEN = 8.04, 19.03       # 4.9 m wide, 5.8 m long
FT_R, RA_R = 5.91, 4.10


def to_uv(x, y):
    return -np.asarray(y), np.asarray(x) + HALF_LEN


def is_three(u, v):
    """Geometric 3-pt test in plot coordinates."""
    d = np.hypot(u, v - HOOP_V)
    return np.where(v <= CORNER_V, np.abs(u) >= CORNER_Y, d >= THREE_R)


TOP3_HALF_ANGLE = 21.5                  # deg; calibrated on SkillCorner 'middle three' labels


def zone_of(u, v):
    """Season-aggregate zone name for plot coordinates (u, v)."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    d, a = np.hypot(u, v - HOOP_V), np.degrees(np.arctan2(u, v - HOOP_V))
    three, side = is_three(u, v), np.where(u < 0, "left", "right")
    z = np.where(d <= RA_R, "restricted_area",
        np.where((np.abs(u) <= KEY_HALF_W) & (v <= KEY_LEN), "paint_non_ra", "mid_range"))
    z = np.where(three & (v <= CORNER_V), np.char.add("corner_3_", side), z)
    z = np.where(three & (v > CORNER_V) & (np.abs(a) > TOP3_HALF_ANGLE), np.char.add("wing_3_", side), z)
    z = np.where(three & (v > CORNER_V) & (np.abs(a) <= TOP3_HALF_ANGLE), "top_3", z)
    return z


def draw_half_court(ax, color="#6b6a66", lw=1.0):
    kw = dict(fill=False, color=color, lw=lw, zorder=5)
    ax.add_patch(Rectangle((-HALF_WID, 0), 2 * HALF_WID, HALF_LEN, **kw))
    ax.add_patch(Rectangle((-KEY_HALF_W, 0), 2 * KEY_HALF_W, KEY_LEN, **kw))
    ax.add_patch(Arc((0, KEY_LEN), 2 * FT_R, 2 * FT_R, theta1=0, theta2=180, **kw))
    ax.add_patch(Circle((0, HOOP_V), 0.75, **kw))
    ax.plot([-2.95, 2.95], [3.94, 3.94], color=color, lw=2 * lw, zorder=5)   # backboard
    ax.add_patch(Arc((0, HOOP_V), 2 * RA_R, 2 * RA_R, theta1=0, theta2=180, **kw))
    theta = np.degrees(np.arcsin(CORNER_Y / THREE_R))
    ax.add_patch(Arc((0, HOOP_V), 2 * THREE_R, 2 * THREE_R,
                     theta1=90 - theta, theta2=90 + theta, **kw))
    for s in (-1, 1):
        ax.plot([s * CORNER_Y] * 2, [0, CORNER_V], color=color, lw=lw, zorder=5)
    ax.set_xlim(-HALF_WID - 0.5, HALF_WID + 0.5)
    ax.set_ylim(HALF_LEN - 12, -0.5)    # hoop at the top, cut the far part of the half
    ax.set_aspect("equal")
    ax.axis("off")


def is_three_xy(x, y):
    """Geometric 3-pt test in SkillCorner coordinates."""
    return is_three(*to_uv(x, y))


def draw_fiba(ax, **kwargs):
    """Vertical FIBA half court from mplbasketball, hoop at the bottom.

    Plot SkillCorner points as (y, x): the attacker's left (+y) then sits on the
    viewer's right, as seen from half court looking at the hoop.
    """
    from mplbasketball import Court
    kwargs = {"line_color": "#6b6a66", "pad": 1.0, **kwargs}
    Court(court_type="fiba", origin="center", units="ft").draw(ax=ax, orientation="vd", **kwargs)
    return ax


# --- chessboard coordinates ----------------------------------------------------
# The half court cut into 5 ft squares, named like a chessboard as seen from half
# court looking at the hoop: files A..J from left to right, ranks 1..7 from the
# baseline. The hoop sits on the E2/F2 border (rank 1 = the strip along the baseline).
FILES = "ABCDEFGHIJ"
SQUARE = 5.0
Y_EDGES = np.arange(-25.0, 25.0 + 0.01, SQUARE)                    # across the width
X_EDGES = np.arange(-HALF_LEN, -HALF_LEN + 35 + 0.01, SQUARE)       # depth from the baseline


def chess_square(x, y):
    """'E2'-style name of the 5 ft square containing SkillCorner point (x, y); '' outside."""
    scalar = np.ndim(x) == 0 and np.ndim(y) == 0
    x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
    f = np.floor((y + 25.0) / SQUARE).astype(int)
    r = np.floor((x + HALF_LEN) / SQUARE).astype(int) + 1
    ok = (f >= 0) & (f < len(FILES)) & (r >= 1) & (r <= len(X_EDGES) - 1)
    names = np.array([FILES[i] if 0 <= i < len(FILES) else "" for i in f])
    out = np.where(ok, np.char.add(names, r.astype(str)), "")
    return str(out[0]) if scalar else out
