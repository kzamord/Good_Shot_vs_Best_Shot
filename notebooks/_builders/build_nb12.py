"""Builds notebooks/12_shot_quality_drivers.ipynb: what makes one shot better than another, in plain numbers.

    python notebooks/_builders/build_nb12.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/12_shot_quality_drivers.ipynb
"""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parents[1] / "12_shot_quality_drivers.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))   # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))     # noqa: E731

md("""
# What makes one shot better than another?

*Analytics Cup 2.0 question, answered with SkillCorner data only.*

The decision model of this project compares every shot with the other options of the ball handler. This notebook
steps back and asks the question of the challenge directly: **how do positioning, defensive pressure, movement
and game context change the quality of a shot?**

- **Shot quality** = SkillCorner's `shotQuality` (make probability, in %), and its value in expected points
  (`shotQuality × 2 or 3`).
- **Shots**: the 1,312 counted field goals of the 10 tracked games that have a SkillCorner shot quality.
- **Variables** are measured from the tracking data at the release frame, in metres and seconds.

Three steps: (1) a linear summary, *one more metre of space = how many points of make probability*;
(2) each factor on its own, in expected points; (3) shot tiers, from *bad shot* to *green light*.
""")

code("""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

try:
    import shotvalue  # noqa: F401
except ImportError:                     # kernel without `pip install .`: use the repository's src/ folder
    sys.path.insert(0, "../src")
from shotvalue import download, paths, pipeline

if not (paths.DATA_DIR / "matches").is_dir():
    download.download()

FT = 0.3048                             # SkillCorner tracking is in feet; everything below is in metres
f = pipeline.shot_table()["fit"]
f = f[f.shotQuality.notna()].copy()
f["shot_type"] = np.where(f.three == 1, "3-pt", "2-pt")
f["pts"] = np.where(f.three == 1, 3, 2)
f["xpts"] = f.shotQuality / 100 * f.pts                     # expected points of the shot
f["scored"] = f.made * f.pts                                # points actually scored
f["rim_m"] = f.distance * FT                                # distance to the rim
f["space_m"] = (f.d1 * FT).clip(upper=3)                    # space to the closest defender (capped at 3 m)
f["def_close"] = f.n_def_6ft                                # defenders within 1.8 m
f["closing_ms"] = (f.def1_closing * FT).clip(-3, 6)         # how fast the closest defender closed in (m/s)
f["clock_s"] = f.shotClock                                  # time left on the shot clock
f["shooter_pp"] = (f.shooter_zone_fg - f.league_zone_fg) * 100   # shooter's season FG% in that zone vs league
print(f"{len(f):,} shots: {(f.three == 0).sum()} two-pointers, {(f.three == 1).sum()} three-pointers")
f[["rim_m", "space_m", "def_close", "closing_ms", "clock_s", "shooter_pp", "shotQuality", "xpts"]].describe().round(2)
""")

md("""
## 1. The linear summary: *y = a·x + b·z + …*

One linear regression per shot type (a two and a three do not react the same way to distance or space):

`shotQuality (%) = intercept + a·rim distance + b·space + c·defenders within 1.8 m + d·closing speed + e·shot clock + f·shooter skill`

Each coefficient reads **"one more unit of this variable, everything else equal, changes the make probability by
this many percentage points"**. The last column turns it into expected points (× 2 or × 3).
This is a summary for reading, not the model used by the app (a gradient boosting that captures curves and
interactions), but it is fitted on the same shots and the same variables.
""")

code("""
LABELS = {"rim_m": "+1 m further from the rim", "space_m": "+1 m of space to the closest defender",
          "def_close": "+1 defender within 1.8 m", "closing_ms": "closest defender closing 1 m/s faster",
          "clock_s": "+10 s left on the shot clock", "shooter_pp": "shooter +10 pts above league FG% in the zone"}
SCALE = {"clock_s": 10, "shooter_pp": 10}                   # report these two per 10 units, easier to read
FORMULA = "shotQuality ~ " + " + ".join(LABELS)

rows, fits = [], {}
for st, g in f.groupby("shot_type"):
    m = smf.ols(FORMULA, g.dropna(subset=list(LABELS))).fit()
    fits[st] = m
    for v, lab in LABELS.items():
        k = SCALE.get(v, 1)
        lo, hi = m.conf_int().loc[v] * k
        rows.append({"Variable": lab, "Shot": st,
                     "make prob.": f"{m.params[v] * k:+.1f} pts  [{lo:+.1f}, {hi:+.1f}]",
                     "expected points": f"{m.params[v] * k / 100 * (3 if st == '3-pt' else 2):+.2f}",
                     "clear effect (p < 0.05)": "yes" if m.pvalues[v] < 0.05 else "no"})
recap = pd.DataFrame(rows)
print({st: f"R² = {m.rsquared:.2f} on {int(m.nobs)} shots" for st, m in fits.items()})
recap.pivot(index="Variable", columns="Shot").swaplevel(axis=1).sort_index(axis=1, level=0, sort_remaining=False).reindex(list(LABELS.values()))
""")

md("""
**How to read it** (two-pointers, from the table above): every metre further from the rim costs about 7 points of
make probability, every metre of space to the closest defender gives back about 17, and each extra defender within
1.8 m takes about 3 more. For three-pointers everything is flatter: the shot is already far, so a metre of space is
worth about 6 points of make probability (still about 0.17 expected points).

The closing speed comes out *positive* once the space is known: a defender who is closing fast is usually one who
was far away, so the shooter had room. What hurts is where the defender *is* at the release, not how fast he
arrived. The shot clock matters a little (a shot taken with 10 more seconds left is 1 to 2 points better).
""")

md("""
## 2. Each factor on its own, in expected points per shot

Same shots, no model: average SkillCorner expected points and the points actually scored, by group.
""")

code("""
def by(col, bins, labels):
    g = f.groupby(pd.cut(f[col], bins, labels=labels), observed=True)
    return g.agg(shots=("xpts", "size"), expected_points=("xpts", "mean"), points_scored=("scored", "mean"),
                 share_of_threes=("three", "mean")).round(2)

space = by("space_m", [-1, 0.9, 1.5, 2.5, 99], ["< 0.9 m", "0.9-1.5 m", "1.5-2.5 m", "> 2.5 m"])
crowd = by("def_close", [-1, 0, 1, 9], ["none", "1", "2 or more"])
clock = by("clock_s", [-1, 4, 14, 24], ["last 4 s", "4-14 s", "> 14 s"])
pd.concat({"Space to the closest defender": space, "Defenders within 1.8 m": crowd,
           "Time left on the shot clock": clock})
""")

code("""
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, st, col in zip(axes, ["2-pt", "3-pt"], ["#c0392b", "#3b6fd4"]):
    g = f[f.shot_type == st]
    b = g.groupby(pd.cut(g.space_m, np.arange(0, 3.01, 0.5)), observed=True).agg(sq=("shotQuality", "mean"), n=("xpts", "size"))
    x = [i.mid for i in b.index]
    ax.plot(x, b.sq, "o-", color=col, lw=2)
    for xi, (sq, n) in zip(x, b.values):
        ax.annotate(f"{sq:.0f}%", (xi, sq), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=9)
    ax.set(title=f"{st} shots", xlabel="space to the closest defender at the release (m)",
           ylabel="SkillCorner make probability (%)", ylim=(20, 80))
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("More space, better shot: the effect is strong for twos, flatter for threes", fontweight="bold")
fig.tight_layout()
""")

md("""
## 3. Shot tiers: from bad shot to green light

Every shot gets a tier from its expected points (SkillCorner shot quality × 2 or 3). The league scores about
**1.0 point per shot**, so a shot above that is better than average. For each tier: what the shot typically looks
like, and how many points those shots really scored (the check that the tiers mean something).
""")

code("""
TIERS = [(-1, 0.8, "Bad shot"), (0.8, 1.0, "Below average"), (1.0, 1.2, "Good shot"),
         (1.2, 1.5, "Excellent shot"), (1.5, 9, "Green light")]
f["tier"] = pd.cut(f.xpts, [t[0] for t in TIERS] + [9], labels=[t[2] for t in TIERS])
tiers = f.groupby("tier", observed=True).agg(
    shots=("xpts", "size"), expected_points=("xpts", "mean"), points_scored=("scored", "mean"),
    at_the_rim=("rim_m", lambda s: (s < 1.5).mean()), threes=("three", "mean"),
    space_m=("space_m", "median"), defenders_within_1_8m=("def_close", "mean"), shot_clock_s=("clock_s", "median"))
tiers.insert(1, "share", tiers.shots / tiers.shots.sum())
tiers.round(2)
""")

md("""
**Reading the tiers.** A *bad shot* is mostly a contested two (less than a metre of space, one or two defenders
within 1.8 m). *Good* and *excellent* shots are mostly threes with room (1.5 to 1.7 m of space). A *green light* is
almost always a shot at the rim (84%), even with a defender close by: at the rim, location beats pressure.
The points actually scored follow the tiers, so the scale is real, not only a model artefact.

## 4. A simple recipe

A rule built from steps 1-3, checked on the same shots.
""")

code("""
open_ = (f.space_m >= 1.8) & (f.def_close == 0)
good_spot = (f.rim_m < 1.5) | (f.three == 1)
time_ok = f.clock_s > 4
rules = {"All shots": pd.Series(True, index=f.index),
         "Open (≥ 1.8 m of space, nobody within 1.8 m)": open_,
         "Open + at the rim or a three": open_ & good_spot,
         "Open + at the rim or a three + more than 4 s on the clock": open_ & good_spot & time_ok,
         "Contested two away from the rim": ~open_ & (f.three == 0) & (f.rim_m >= 1.5)}
pd.DataFrame({k: {"shots": int(m.sum()), "share": m.mean(), "expected_points": f.xpts[m].mean(),
                  "points_scored": f.scored[m].mean()} for k, m in rules.items()}).T.round(2)
""")

md("""
## Summary

- **Space is the first driver.** Open shots (nobody within 1.8 m) are worth about 1.25 points against 0.96 for the
  others; for a two, each metre of space adds about 17 points of make probability.
- **Location comes with it.** Each metre further from the rim costs about 7 points of make probability on a two;
  the mid-range is the worst trade-off (see notebook 11, Popovich vs D'Antoni).
- **Crowding and time.** Each extra defender within 1.8 m costs a few more points; shots in the last 4 seconds of
  the shot clock are the weakest (0.92 points against 1.11 with more than 14 s left).
- **Recipe.** An open shot at the rim or from three is worth 1.29 expected points (1.20 actually scored), a contested
  two away from the rim 0.78 (0.79 scored). Adding a shot-clock condition changes nothing once the shot is open.
- **Green light** = at the rim, or open behind the arc. That is what the decision model rewards when it compares
  the shot with the passes the ball handler had.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                "language_info": {"name": "python"}})
nbf.write(nb, OUT)
print("written", OUT)
