"""Unit tests that need no data."""
import numpy as np
import pandas as pd
import pytest

from shotvalue import court as C, model as xm


def test_three_point_line():
    hoop_x = C.HOOP_X
    assert not C.is_three_xy(hoop_x + 10, 0)           # 10 ft in front of the rim: a two
    assert C.is_three_xy(hoop_x + 25, 0)               # 25 ft straight on: a three
    assert C.is_three_xy(-44.0, 23.0)                  # deep corner, 1.6 ft from the sideline
    assert not C.is_three_xy(-44.0, 20.0)              # inside the corner line


def test_zones():
    u, v = C.to_uv(np.array([C.HOOP_X + 2, C.HOOP_X + 12, C.HOOP_X + 25]), np.array([0.0, 0.0, 0.0]))
    assert list(C.zone_of(u, v)) == ["restricted_area", "paint_non_ra", "top_3"]


def test_chess_square():
    assert C.chess_square(np.array([-44.0]), np.array([0.5]))[0][1] == "1"     # first rank on the baseline


class _Const:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        return np.column_stack([1 - np.full(len(X), self.p), np.full(len(X), self.p)])


def _bundles(p_make, p_foul, ft=0.75, and_one=0.2):
    feats = ["distance", "three"]
    lo, hi = pd.Series(-1e9, index=feats), pd.Series(1e9, index=feats)
    xfg = {"model": _Const(p_make), "features": feats, "lo": lo, "hi": hi}
    flo, fhi = pd.Series(-1e9, index=xm.FOUL_FEATURES), pd.Series(1e9, index=xm.FOUL_FEATURES)
    foul = {"model": _Const(p_foul), "features": xm.FOUL_FEATURES, "lo": flo, "hi": fhi,
            "ft_pct": ft, "make_when_fouled": and_one}
    return xfg, foul


def test_english_labels():
    from shotvalue.labels import actions_en
    assert actions_en("écran sans ballon → passe → tir") == "off-ball screen → pass → shot"
    assert actions_en("pick · switch → closeout") == "pick · switch → closeout"      # SkillCorner terms unchanged
    assert actions_en(None) is None


def test_open_shot_of_a_weak_shooter_is_worth_less():
    xfg, _ = _bundles(0.40, 0.0)
    xfg.update({"skill_beta": 0.7, "league_zone_fg": {"top_3": 0.35}})
    X = pd.DataFrame({"distance": [24.0] * 3, "three": [1.0] * 3, "zone": ["top_3"] * 3,
                      "shooter_zone_fg": [0.30, 0.35, 0.40]})
    weak, average, good = xm.predict_xfg(xfg, X)
    assert weak < average < good
    assert average == pytest.approx(0.40)                       # league-average shooter: unchanged
    assert xm.predict_xfg({**xfg, "skill_beta": None}, X) == pytest.approx([0.40] * 3)


@pytest.mark.parametrize("three,v", [(0.0, 2), (1.0, 3)])
def test_expected_points_with_free_throws(three, v):
    X = pd.DataFrame({"distance": [20.0], "three": [three], "d1": [4.0], "n_def_6ft": [1.0], "def1_closing": [0.0]})
    xfg, foul = _bundles(0.4, 0.1)
    assert xm.predict_xpts(xfg, X)[0] == pytest.approx(0.4 * v)                 # no fouls: xFG x value
    expected = 0.9 * 0.4 * v + 0.1 * (0.2 * (v + 0.75) + 0.8 * v * 0.75)
    assert xm.predict_xpts(xfg, X, foul)[0] == pytest.approx(expected)
    assert xm.xpts_from_xfg([0.4], X, foul)[0] == pytest.approx(expected)
