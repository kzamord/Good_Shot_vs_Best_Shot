"""Where shotvalue reads the data and writes its models, caches and figures.

Resolution order for the project home:
1. the SHOTVALUE_HOME environment variable;
2. the repository root, when the package runs from a clone (``src/shotvalue``);
3. ``~/.shotvalue`` otherwise (e.g. a plain ``pip install``).

The SkillCorner data folder defaults to ``<home>/opendata-basketball/data`` (the
layout of ``git clone https://github.com/SkillCorner/opendata-basketball``, or of
``shotvalue download``). Point SKILLCORNER_BASKET_DATA elsewhere to reuse a copy.
"""
import os
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]


def _home():
    if os.environ.get("SHOTVALUE_HOME"):
        return Path(os.environ["SHOTVALUE_HOME"]).expanduser().resolve()
    if (_REPO / "pyproject.toml").exists():
        return _REPO
    return Path.home() / ".shotvalue"


HOME = _home()
DATA_DIR = Path(os.environ.get("SKILLCORNER_BASKET_DATA", HOME / "opendata-basketball" / "data"))
CACHE_DIR = HOME / "cache"
MODELS_DIR = HOME / "models"
FIGURES_DIR = HOME / "figures"
