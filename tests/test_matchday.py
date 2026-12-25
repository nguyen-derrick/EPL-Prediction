"""Tests for the single-match predictions. They need no internet."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matchday

STRENGTHS = pd.DataFrame({"attack": {"Strong": 0.4, "Weak": -0.4}, "defence": {"Strong": 0.3, "Weak": -0.3}})


def test_every_result_adds_up():
    scores, _, _ = matchday.match(0.2, 0.2, STRENGTHS, "Strong", "Weak", runs=2_000)
    assert abs(matchday.results(scores).sum() - 1) < 0.001
    assert sum(matchday.whole_percents([1 / 3, 1 / 3, 1 / 3])) == 100


def test_the_better_team_is_favoured_and_home_helps():
    at_home = matchday.results(matchday.match(0.2, 0.2, STRENGTHS, "Strong", "Weak", runs=2_000)[0])
    away = matchday.results(matchday.match(0.2, 0.2, STRENGTHS, "Weak", "Strong", runs=2_000)[0])
    assert at_home[0] > at_home[2]
    assert at_home[0] > away[2] > away[0]


def test_scorers():
    assert matchday.to_score(2.0, 0.3, 88) > matchday.to_score(1.0, 0.3, 88) > matchday.to_score(1.0, 0.3, 45)
    one_good_day = matchday.share_per_90(1.0, 20, 16, 90)
    assert matchday.TYPICAL < one_good_day < 1.0 / 20 * 16
    assert 0 < matchday.to_score(np.float64(3), 0.5, 90) < 1
