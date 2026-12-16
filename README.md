# Good shot vs best shot

*Analytics Cup 2.0, basketball track (Shot Quality). SkillCorner Liga ACB 2025-26 open data only.*

**Video:** *(YouTube link)* · **Live app:** [good-shot-vs-best-shot.streamlit.app](https://good-shot-vs-best-shot.streamlit.app/) (or run it locally, see [Run it](#run-it-clean-environment-python-312)) · **Licence:** MIT

## What

Shot-quality models answer *"how good was this shot?"*. A coach asks a different question: *"was shooting
the right decision?"* This project values **every option the ball handler had at the moment of the shot**
(shoot, keep the ball, or pass to each of the four teammates) on the same scale, expected points, and
compares the shot taken with the best alternative. It ships as a Python package (`shotvalue`), a coach app
and a live replay that shows the value of each option updating frame by frame.

## Why

![Popovich vs D'Antoni](docs/fig1_popovich_vs_dantoni.png)

*Figure 1. Two definitions of a good shot. Across the whole ACB season, the mid-range goes in more often than
the corner three (41% vs 38%), but it is worth far less (0.81 vs 1.13 points per shot).*

Basketball has always chased what Gregg Popovich calls the best possible shot. For years it meant the
highest-percentage shot; Mike D'Antoni made it the most profitable one, "a subtle nuance, but a fundamental one"
([Le Crossover](https://www.youtube.com/watch?v=weFKTJHCC04&t=2674s), 44:34). Both judge the shot in isolation. Possession by possession, the two schools pick the same option 61% of the
time, but the real waste is elsewhere: shots taken while a teammate's option was better *on both criteria*.
A good shot can still be the wrong decision.

## How

For each of the 1,385 located shots of the 10 tracked games, at the release frame:

- **Shoot.** SkillCorner's `shotQuality`, plus two additions. A **shooter adjustment**:
  `logit(p') = logit(p) + β·[logit(shooter zone FG%) − logit(league zone FG%)]`, with the shooter's season
  FG% computed from the season aggregates *minus the 10 tracked games* (no leak); β = 0.72 is fitted
  leave-one-game-out (log loss 0.6145 → 0.6124). And **free throws**: a foul model (AUC 0.76) with ACB
  free-throw (76.5%) and and-one (22%) rates.
- **Pass to a teammate.** A portable shot model trained to imitate `shotQuality` from tracking features
  scores the shot the receiver would get *after* the catch: a kinematic model moves every defender toward
  him during the pass and the catch (validated on 557 real catch-and-shoots: 0.56 m error vs 1.71 m for a
  frozen defence). The value is multiplied by `1 − turnover risk`, from a pass-interception model (AUC 0.79).
- **Keep the ball.** The expected points of a possession continuing with that much time left, estimated on
  3,463 half-court touches without a shot (0.84 pt with 20 s left, 0.73 pt with 2 s).

A shot is flagged **"better pass"** when a pass was worth at least 0.2 pt more, **"too early"** when keeping
the ball was. The same values drive the live replay:

![Live replay](docs/fig2_better_pass.gif)

*Figure 2. Daniel Perez's layup (0.80 expected points) while a pass to #8 Alex Reyes, alone in the corner,
was worth 1.55. Attackers are coloured by the value of a pass to them, defenders are numbered purple discs,
the bar chart is the ball handler's option set. He scored anyway: an outcome is not a decision.*

## Results

- **32% of shots** had a clearly better pass and **5%** were taken too early. Floaters (62%) and pull-ups (40%)
  are the most questionable; catch-and-shoots (16%) and dunks (12%) the least.
- **What makes a shot better.** Space first: open shots (nobody within 1.8 m) are worth 1.25 pt vs 0.96;
  shots in the last 4 s of the clock only 0.92 ([notebook 12](notebooks/12_shot_quality_drivers.ipynb)).
- **Validation.** Flagged shots actually scored **0.61 points** against **1.12** for the others.
- **Robustness.** With turnover risk tripled the share drops to 24% (19% at ×5); with all 10 players
  detected it is 30%.
- **Coach tool.** For any game, every chance is numbered with clock, offensive build-up (pick, handoff…),
  defensive coverage, outcome and verdict, with ★ on key actions and a replay for each (216 chances and 79
  key actions in Manresa–Granada).

## Limits

- 10 tracked games: team and player rankings are within the noise and are not reported as conclusions.
- The best of four passes is a maximum, hence slightly optimistic; the 0.2 pt threshold absorbs part of it.
- The counterfactual is never observed: nobody knows what Reyes would have scored.
- Our portable shot model is weaker than SkillCorner's (log loss 0.640 vs 0.612), which is why the shot
  actually taken always uses SkillCorner's value.

## Implications and open-source potential

Coaches get decision feedback rather than outcome feedback: a made shot can be flagged, a miss can be a good
choice. Players get a ranking of their reads, not of their percentages. Because the package only needs
SkillCorner's standard tracking and Dynamic Events, it runs on any competition with the same format, and
every block (shot model, defender arrival, turnover risk, keep value) is a separate, documented function
that others can replace or reuse.

## Run it (clean environment, Python 3.12)

```bash
git clone https://github.com/kzamord/Good_Shot_vs_Best_Shot.git
cd Good_Shot_vs_Best_Shot
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt   # exact versions behind the numbers above
pip install .
shotvalue download     # SkillCorner open data from GitHub (~400 MB, not stored in this repo)
shotvalue build        # trains the 3 models and scores every shot (about a minute)
```

Walk-through of the results: `pip install jupyter` then open **`submission.ipynb`**. Optional check of the published
numbers: `pip install ".[dev]"` then `pytest`.

Coach app (also downloads and builds on first launch):

```bash
pip install ".[app]"
streamlit run app/streamlit_app.py
```

Python API:

```python
from shotvalue import ShotValue
sv = ShotValue()
sv.shot_options("shot-114243-4-118")          # every option at release, best first
sv.verdict("shot-114243-4-118")
sv.replay("shot-114243-4-118", "clip.mp4")    # live replay
sv.match_index(114243)                        # every chance of a game
```

## Repository

`submission.ipynb` results walk-through · `src/shotvalue/` package · `app/` Streamlit app · `notebooks/` step-by-step analysis (in French, the
author's working language) · `tests/` · `docs/` README figures (`python docs/make_readme_figures.py`).
Data: [SkillCorner opendata-basketball](https://github.com/SkillCorner/opendata-basketball), downloaded, never
committed.
