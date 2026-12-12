"""Builds submission.ipynb (repository root): the English, self-contained entry point of the
Analytics Cup submission. Run it, then execute the notebook:

    python notebooks/_builders/build_submission.py
    jupyter nbconvert --to notebook --execute --inplace submission.ipynb
"""
from pathlib import Path

import nbformat as nbf

OUT = Path(__file__).resolve().parents[2] / "submission.ipynb"
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))   # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))     # noqa: E731

md("""
# Good shot vs best shot

*Analytics Cup 2.0, basketball track (Shot Quality). SkillCorner Liga ACB 2025-26 open data only.*

Shot-quality models answer *"how good was this shot?"*. A coach asks *"was shooting the right decision?"*.
For every shot of the 10 tracked games, this notebook values **every option the ball handler had at the release**
(shoot, keep the ball, pass to each teammate) in expected points, and compares the shot taken with the best one.

It runs from a fresh clone (see the README): the first run downloads the SkillCorner open data (~400 MB, never
stored in the repository) and trains the three models (about a minute). The step-by-step analysis behind each
block is in `notebooks/` (in French).
""")

code("""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import shotvalue  # noqa: F401
except ImportError:                     # kernel without `pip install .`: use the repository's src/ folder
    sys.path.insert(0, "src")
from shotvalue import ShotValue, download, paths, plots

if not (paths.DATA_DIR / "matches").is_dir():
    download.download()                 # SkillCorner open data from GitHub
sv = ShotValue()                        # builds the models and scores every shot on first use
pd.set_option("display.precision", 2)
""")

md("""
## 1. Why: two definitions of a good shot

Popovich prefers the shot most likely to go in, D'Antoni the shot worth the most points. Across the whole ACB
season, the mid-range goes in more often than the corner three but is worth far less per shot.
""")

code("""
plots.popovich_dantoni()
plt.tight_layout()
plt.show()
plots.season_zone_table().round(3)
""")

md("""
## 2. How: every option at the release, in expected points

* **Shoot**: SkillCorner `shotQuality`, adjusted for the shooter (season FG% in the zone, without the 10 tracked
  games), plus the free throws the shot can draw.
* **Pass**: the shot the receiver would take after the catch, once the defenders have closed out (kinematic model),
  times the probability that the pass is not intercepted.
* **Keep the ball**: expected points of a possession that continues with that much time left on the shot clock.

Example: Daniel Perez's layup (clip 2 of the video).
""")

code("""
SHOT = "shot-114243-4-118"
print(sv.verdict(SHOT))
FT = 0.3048                             # SkillCorner tracking is in feet; distances shown in metres
o = sv.shot_options(SHOT)
pd.DataFrame({"option": o.option, "player": o.player, "expected points": o.xpts, "make prob.": o.xfg,
              "turnover risk": o.p_perte, "to the rim (m)": o.distance * FT, "closest defender (m)": o.d1 * FT})
""")

code("""
fig, ax = plt.subplots(figsize=(6.4, 6.4))
sv.snapshot(SHOT, ax=ax)
plt.show()
""")

md("""
## 3. Results

A shot is flagged **better pass** when a pass was worth at least 0.2 pt more, **too early** when keeping the ball was.
""")

code("""
d = sv.decisions
flagged = d.better_pass | d.too_early
print(f"{len(d)} shots · better pass {d.better_pass.mean():.0%} · too early {d.too_early.mean():.0%} · "
      f"good decisions {(~flagged).mean():.0%}")
d.groupby("complexShotType").agg(shots=("gap", "size"), better_pass=("better_pass", "mean"),
                                 shot_value=("xpts_taken", "mean")).sort_values("shots", ascending=False).head(8)
""")

md("""
**Validation.** Points actually scored (field goals) by the flagged shots and by the others: the flag picks the
shots that really produced less.
""")

code("""
points = d.outcome * d.value
pd.DataFrame({"shots": d.groupby("better_pass").size(), "points scored per shot": points.groupby(d.better_pass).mean(),
              "value of the shot taken": d.groupby("better_pass").xpts_taken.mean(),
              "best pass available": d.groupby("better_pass").best_pass.mean()}).rename(
    index={False: "not flagged", True: "better pass flagged"})
""")

code("""
import json
s = json.loads((paths.CACHE_DIR / "summary.json").read_text())
print(f"Leave-one-game-out log loss: SkillCorner {s['log_loss_skillcorner']:.4f} -> {s['log_loss_skillcorner_shooter']:.4f} "
      f"with the shooter adjustment (beta = {s['skill_beta_skillcorner']:.2f}); our portable model "
      f"{s['log_loss_student']:.4f} -> {s['log_loss_student_shooter']:.4f}; zone average {s['log_loss_zone']:.4f}")
""")

md("""
## 4. The coach tool

Every possession of a game, numbered, with the offensive build-up, the defensive coverage, the outcome and the
decision verdict. ★ marks the key actions to review (missed pass, too early, excellent choice, turnover).
The same index drives the web app (`streamlit run app/streamlit_app.py`).
""")

code("""
idx = sv.match_index(114243)
print(f"{idx.attrs['home']} – {idx.attrs['away']}: {len(idx)} possessions, {(idx['Key action'] != '').sum()} key actions")
idx[idx["Key action"] != ""][["#", "Quarter", "Clock", "Offense", "Player", "Outcome", "Verdict", "Key action"]].head(10)
""")

md("""
Live replay of a play (court + options panel, updated frame by frame). Set `RENDER = True` to build it
(about 30 s, needs `imageio-ffmpeg`, installed with the requirements).
""")

code("""
RENDER = False
if RENDER:
    from IPython.display import Video
    path = sv.replay(SHOT, paths.CACHE_DIR / "replay_example.mp4")
    display(Video(str(path), embed=True, width=800))
""")

md("""
## 5. Limits

* 10 tracked games: team and player rankings are within the noise and are not reported as conclusions.
* The best of four passes is a maximum, hence slightly optimistic; the 0.2 pt threshold absorbs part of it.
* The counterfactual (what the pass would really have produced) is never observed.
* The shot clock is read a few frames before the release, as it is sometimes reset on the release frame.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                "language_info": {"name": "python"}})
nbf.write(nb, OUT)
print("written", OUT)
