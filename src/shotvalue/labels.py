"""English display labels.

The analysis vocabulary (sequences.ACTIONS, tactics) stays as it is, because the
exploration notebooks and the tactic rules rely on it; it is translated only when
shown to a user (coach index, replays, app).
"""
import re

ACTION_EN = {
    "écran sans ballon": "off-ball screen",
    "rebond offensif": "offensive rebound",
    "attaque placée": "half court",
    "tir direct": "direct shot",
    "poste bas": "post-up",
    "passe": "pass",
    "écran": "screen",
    "tir": "shot",
    "aucune action défensive détectée": "no defensive action detected",
    "aucune": "none",
}
_PATTERN = re.compile("|".join(re.escape(k) for k in sorted(ACTION_EN, key=len, reverse=True)))


def actions_en(text):
    """'pick → passe → tir' -> 'pick → pass → shot' (longest names first, so
    'écran sans ballon' is not read as 'écran')."""
    if not isinstance(text, str):
        return text
    return _PATTERN.sub(lambda m: ACTION_EN[m.group(0)], text)


