"""Checks on the model. Run `python predict.py` once first: most tests need data/."""

import numpy as np
import pandas as pd
import pytest

import predict as p

needs_data = pytest.mark.skipif(
    not (p.DATA / f"{p.CURRENT}.csv").exists(), reason="run predict.py first to download the data"
)


@pytest.fixture(scope="module")
def seasons():
    return p.load_matches()


def games(rows):
    columns = ["HomeTeam", "AwayTeam", "FTHG", "FTAG", "HST", "AST"]
    table = pd.DataFrame(rows, columns=columns)
    table["Date"] = pd.Timestamp("2020-01-01")
    return table


def test_table_counts_points_goals_and_deductions():
    played = games([("A", "B", 2, 0, 5, 1), ("B", "A", 1, 1, 3, 3), ("C", "A", 0, 1, 2, 4)])
    table = p.make_table(played)
    assert list(table.index) == ["A", "B", "C"]
    assert table.loc["A", ["played", "points", "gf", "ga", "gd"]].tolist() == [3, 7, 4, 1, 3]
    assert p.make_table(played, {"A": 7}).points["A"] == 0


def test_better_team_gets_higher_strengths():
    rows = [("A", "B", 3, 0, 9, 1), ("B", "A", 0, 2, 1, 8)] * 5
    _, _, strengths = p.fit_strengths(games(rows))
    assert strengths.attack["A"] > strengths.attack["B"]
    assert strengths.defence["A"] > strengths.defence["B"]


def test_picks_share_credit_for_ties():
    score = pd.Series({"A": 3, "B": 2, "C": 2, "D": 1})
    assert p.picks_right(score, ["A", "B"], 2) == 1.5


@needs_data
def test_simulation_starts_from_the_real_table(seasons):
    """With no matches left to play, the simulated table is the real one."""
    for code in ("2223", "2526"):
        real = p.make_table(seasons[code])
        result = p.simulate_season(seasons, code, seasons[code], np.random.default_rng(0), 50)
        table = p.summarise(result["points"], result["places"], result["teams"]).loc[real.index]
        assert (table.expected_points == real.points).all()
        assert (table.low == real.points).all() and (table.high == real.points).all()
        assert table.title.iloc[0] == 1 and (table.relegated.iloc[-3:] == 1).all()


@needs_data
def test_known_final_tables(seasons):
    table = p.make_table(seasons["2223"])
    assert table.index[0] == "Man City" and table.points.iloc[0] == 89
    assert list(table.index[-3:]) == ["Leicester", "Leeds", "Southampton"]
    table = p.make_table(seasons["2324"], p.DEDUCTIONS["2324"])
    assert table.points["Everton"] == 40 and table.points["Nott'm Forest"] == 32


@needs_data
def test_fixtures_and_chances_add_up(seasons):
    played = seasons[p.CURRENT]
    teams = p.teams_in(played)
    home, away = p.unplayed_fixtures(played, teams)
    assert len(home) == 380 - len(played)
    left = np.bincount(home, minlength=20) + np.bincount(away, minlength=20)
    assert (p.make_table(played).played.loc[teams].to_numpy() + left == 38).all()

    this_season, next_season = p.forecast(seasons, runs=500)
    assert this_season[["title", "top4", "relegated"]].sum().round(6).tolist() == [1, 4, 3]
    # 17 current teams stay up in every run, and the three promoted slots share one row.
    assert next_season.in_league.drop("Promoted team").sum() == pytest.approx(17)
    slots = pd.Series(1, next_season.index).mask(next_season.index == "Promoted team", 3)
    assert (next_season.title * slots).sum() == pytest.approx(1)


@needs_data
def test_no_look_ahead(seasons):
    """Changing every result after the forecast date must not change the forecast."""
    code = "2324"
    changed = dict(seasons)
    for c in p.SEASONS[p.SEASONS.index(code):]:
        altered = seasons[c].copy()
        start = p.CUT if c == code else 0
        columns = ["FTHG", "FTAG", "HST", "AST"]
        altered.iloc[start:, [altered.columns.get_loc(k) for k in columns]] = [9, 0, 20, 0]
        changed[c] = altered

    def run(data):
        rng = np.random.default_rng(1)
        now = p.simulate_season(data, code, data[code].iloc[: p.CUT], rng, 200)
        return now["points"], p.simulate_next(now, p.promoted_history(data, code), rng)[0]

    for before, after in zip(run(seasons), run(changed)):
        np.testing.assert_array_equal(before, after)


@needs_data
def test_notebook_date_matches_its_own_points(seasons):
    """The notebook saved each team's points so far, which gives its forecast date."""
    season = seasons["2223"]
    now = p.make_table(season[season.Date <= p.NOTEBOOK_DATE]).points
    assert now[["Arsenal", "Man City", "Newcastle", "Wolves"]].tolist() == [37, 32, 30, 10]


def test_notebook_predictions_are_read_from_the_file():
    table = p.notebook_predictions()
    assert table.shape == (20, 3) and table.notna().all().all()
    assert (table.idxmax() == "Arsenal").all()
    assert table.loc["Arsenal"].tolist() == [98, 97, 90]
