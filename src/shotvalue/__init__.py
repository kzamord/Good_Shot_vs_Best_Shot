"""shotvalue — good shot vs best shot: the value of every option of the ball handler,
from SkillCorner basketball tracking data (Liga ACB 2025-26 open data)."""
__version__ = "0.1.0"


def __getattr__(name):            # lazy, so `import shotvalue` stays light
    if name == "ShotValue":
        from .api import ShotValue
        return ShotValue
    raise AttributeError(name)
