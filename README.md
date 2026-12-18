# Good shot vs best shot

*Analytics Cup 2.0, basketball track (Shot Quality). SkillCorner Liga ACB 2025-26 open data only.*

**Video:** [youtu.be/rR2nRrevd-I](https://youtu.be/rR2nRrevd-I) · **Live app:** [good-shot-vs-best-shot.streamlit.app](https://good-shot-vs-best-shot.streamlit.app/) (or [run it locally](#run-it-clean-environment-python-312)) · **Licence:** MIT

## What makes one shot better than another?

The shooter's position, the defenders, the time left to shoot, or something else?

Shot-quality models answer *"how good was this shot?"*. Coaches and analysts often ask a different question:
*"was shooting the right decision?"*. This project values **every option the ball handler had at the shot**
(shoot, keep the ball, or pass to one of the four teammates) on the same scale, expected points, and compares the shot taken with the best alternative. It ships as a Python package (`shotvalue`), a coach app and
a live replay showing each option's value frame by frame.

## How I got the idea

I was listening to a podcast about Steph Curry ([Le Crossover](https://www.youtube.com/watch?v=weFKTJHCC04&t=2674s),
44:34) where they discussed two visions of the best shot:

- **Gregg Popovich**, former head coach of the San Antonio Spurs: the best shot is the **highest-percentage**
  one, such as an open mid-range shot close to the paint.
- **Mike D'Antoni**, former head coach of the New York Knicks: the best shot is the **most profitable** one.
  In high volume, threes bring more points than twos, and the shot must come within seven seconds, before
  the defence gets back in position.

The chart below shows it: a mid-range shot goes in more often than a three, but brings fewer points.

![Popovich vs D'Antoni](docs/fig1_popovich_vs_dantoni.png)

*Figure 1. Whole ACB season: mid-range 41% vs corner three 38%, but 0.81 vs 1.13 points per shot.*

I don't pick a side: each view is right depending on the situation, and the goal is to find **the best
decision** on each play.

## How does it work?

For each of the 1,385 located shots of the 10 tracked games, at the release frame:

- **Shoot.** SkillCorner's `shotQuality`, plus two additions. First, a **shooter adjustment**, so the shooter's
  own skill counts:
  `logit(p') = logit(p) + β·[logit(shooter zone FG%) − logit(league zone FG%)]`, with the shooter's season FG%
  excluding the 10 tracked games (no leak) and β = 0.72 fitted leave-one-game-out. Second,
  **free throws**: a foul model (AUC 0.76) with ACB free-throw (76.5%) and and-one (22%) rates.
- **Pass to a teammate.** The receiver did not shoot, so SkillCorner gives no value for him. A portable shot
  model, trained to imitate `shotQuality` from tracking features, scores the shot he would get *after* the
  catch. Since defenders keep moving, a kinematic model moves every defender toward him during the pass and the
  catch (0.56 m error on 557 real catch-and-shoots, vs 1.71 m for a frozen defence). The value is
  multiplied by `1 − turnover risk`, from a pass-interception model (AUC 0.79).
- **Keep the ball.** What a possession still scores with that much time left, from 3,463 half-court touches
  without a shot (0.84 pt with 20 s left, 0.73 pt with 2 s).

A shot is flagged **"better pass"** when a pass was worth at least 0.2 pt more, and **"too early"** when keeping
the ball was. The same values drive the live replay:

![Live replay](docs/fig2_better_pass.gif)

*Figure 2. Daniel Perez's layup (0.80 xPts) while a pass to #8 Alex Reyes, alone in the corner, was worth
1.55. He scored anyway: an outcome is not a decision.*

## Results

- **Shot decisions.** 32% of shots had a clearly better pass and 5% were taken too early: **9.1 expected points
  per team and game** left on the table. Flagged shots actually scored **0.61 points**, against **1.12**
  for the others.
- **What makes a shot better.** Space first: open shots (nobody within 1.8 m) are worth 1.25 pt against 0.96;
  on a two, each metre of space adds 17 points of make probability. Shots in the last 4 s of the clock are
  worth only 0.92 ([notebook 12](notebooks/12_shot_quality_drivers.ipynb)).
- **Where and how.** The right corner three scored like a layup (1.23 per shot); the best build-ups are transition → pass
  → shot and pass → pick → pass → shot ([notebook 03](notebooks/03_exploration_des_tirs.ipynb)).

## Implications and open-source potential

**A tool for coaches and analysts.** The app turns every game into a list of decisions to review. A coach can
review key plays with the staff, show a player on video the better option, or scout how an opponent or a
player creates and wastes shots before building a game plan.

The package only needs SkillCorner's standard tracking and Dynamic Events, so it runs on any competition in that
format; each block (shot model, defender arrival, turnover risk, keep value) is a separate function others can
reuse or replace.

## Limits and next steps

- **10 tracked games.** Team and player rankings are within the noise, so they are not reported as
  conclusions; more games would firm up the trends.
- **One moment per play.** Options are valued at the release only, not at every pass and drive.
- **Simplified defence.** One defender closes out on the receiver (no chain rotations); zones are not labelled.
- **More context:** defensive tactic (switch, zone), home or away, and fatigue (minutes played, distance run,
  both measurable from the tracking).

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

Results walk-through: `pip install jupyter`, open **`submission.ipynb`**. Tests: `pip install ".[dev]"`, `pytest`.

Coach app (also downloads and builds on first launch):

```bash
pip install ".[app]"
streamlit run app/streamlit_app.py
```

## Repository

`submission.ipynb` walk-through · `src/shotvalue/` package (Python API: `ShotValue`) · `app/` Streamlit app ·
`notebooks/` step-by-step analysis (in French) · `tests/` · `docs/` README figures.
Data: [SkillCorner opendata-basketball](https://github.com/SkillCorner/opendata-basketball), never committed.
