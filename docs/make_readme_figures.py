"""Rebuild the two README figures (run after `shotvalue build`):

    python docs/make_readme_figures.py
"""
from pathlib import Path

from matplotlib import pyplot as plt

from shotvalue import ShotValue, plots

OUT = Path(__file__).resolve().parent
CLIP = "shot-114243-4-118"   # Daniel Perez layup (0.80) vs pass to #8 Alex Reyes (1.55): clip 2 of the video


def main():
    ax = plots.popovich_dantoni()
    ax.figure.tight_layout()
    ax.figure.savefig(OUT / "fig1_popovich_vs_dantoni.png", dpi=130)
    plt.close(ax.figure)
    sv = ShotValue()
    sv.replay(CLIP, OUT / "fig2_better_pass.gif", formats=("gif",))
    print("written", OUT)


if __name__ == "__main__":
    main()
