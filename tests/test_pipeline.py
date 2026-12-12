"""End-to-end check against the published numbers. Skipped when the data is not downloaded
(run `shotvalue download` first). Takes about a minute."""
import pytest

from shotvalue import paths

pytestmark = pytest.mark.skipif(not (paths.DATA_DIR / "matches").is_dir(), reason="SkillCorner data not downloaded")


@pytest.fixture(scope="module")
def summary(tmp_path_factory, monkeypatch_module):
    home = tmp_path_factory.mktemp("home")
    for name in ("CACHE_DIR", "MODELS_DIR", "FIGURES_DIR"):
        monkeypatch_module.setattr(paths, name, home / name.lower())
    from shotvalue import data, pipeline, tracking
    monkeypatch_module.setattr(data, "CACHE_DIR", paths.CACHE_DIR)
    monkeypatch_module.setattr(tracking, "CACHE_DIR", paths.CACHE_DIR)
    return pipeline.build(verbose=False)


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def test_headline_numbers(summary):
    assert summary["shots"] == 1385
    assert summary["log_loss_skillcorner"] == pytest.approx(0.615, abs=0.002)
    assert summary["log_loss_student"] < summary["log_loss_zone"]
    assert summary["better_pass_share"] == pytest.approx(0.320, abs=0.01)
    assert summary["too_early_share"] == pytest.approx(0.056, abs=0.01)


def test_shooter_adjustment_helps(summary):
    # validated leave-one-game-out, with season skill computed without the tracked games
    assert summary["log_loss_student_shooter"] < summary["log_loss_student"]
    assert summary["log_loss_skillcorner_shooter"] < summary["log_loss_skillcorner"]
    assert 0.3 < summary["skill_beta"] < 1.2          # ~0.7; a value near 2 would signal the season-skill leak is back
