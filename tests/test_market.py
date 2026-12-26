"""Tests for learning from prices. They need no internet."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import market
import matchday
import predict


def event(prices=("+370", "+260", "-130"), state="pre"):
    """One match, laid out like the real feed: prices sit under moneyline, side, close."""
    home, draw, away = prices
    odds = {"overUnder": 2.5, "drawOdds": {"moneyLine": 260},
            "moneyline": {"home": {"close": {"odds": home}}, "draw": {"close": {"odds": draw}}, "away": {"close": {"odds": away}}},
            "total": {"over": {"close": {"odds": "+100"}}, "under": {"close": {"odds": "-135"}}}}
    teams = [{"homeAway": "home", "team": {"displayName": "Hull City"}}, {"homeAway": "away", "team": {"displayName": "Leeds United"}}]
    return {"status": {"type": {"state": state}}, "competitions": [{"odds": [odds], "competitors": teams}]}


def test_implied_goals_finds_the_goals_behind_a_price():
    scores = market.score_chances([1.7], [0.9])
    chances, over = market.result_chances(scores)[0], scores[0][np.add.outer(market.GOALS, market.GOALS) > 2].sum()
    # A bookmaker's margin makes every price a little worse. It should not change the answer.
    home, away = market.implied_goals(1 / (chances * 1.05), over)
    assert home == pytest.approx(1.7, abs=0.05) and away == pytest.approx(0.9, abs=0.05)


def test_the_feed_is_read():
    found = matchday.read_prices([event()])
    assert list(found) == ["Hull"]
    home, away = found["Hull"]
    assert away > home
    assert market.result_chances(market.score_chances([home], [away]))[0][2] == pytest.approx(0.53, abs=0.03)


def test_started_or_unpriced_matches_are_left_out():
    assert matchday.read_prices([event(state="in"), event(prices=(None, "+260", "-130"))]) == {}
    no_odds = event()
    no_odds["competitions"][0]["odds"] = None
    assert matchday.read_prices([no_odds]) == {}


def test_american_prices():
    assert matchday.decimal("+240") == pytest.approx(3.4)
    assert matchday.decimal("-150") == pytest.approx(1.6667, abs=0.001)
    assert matchday.decimal("EVEN") == 2


def test_a_price_moves_the_prediction_halfway():
    s = pd.DataFrame({"attack": {"A": 0.0, "B": 0.0}, "defence": {"A": 0.0, "B": 0.0}})
    plain = matchday.match(0.2, 0.2, s, "A", "B", runs=2_000)
    priced = matchday.match(0.2, 0.2, s, "A", "B", runs=2_000, price=(0.6, 2.4))
    assert priced[1] < plain[1] and priced[2] > plain[2]
    assert market.blend((1.0, 4.0), (4.0, 1.0)) == (2.0, 2.0)


def test_strengths_follow_prices_not_lucky_scores():
    seasons = market.load_matches("2026-12-21")
    now = seasons[predict.CURRENT]
    lucky = now.copy()
    mine = lucky.HomeTeam == "Hull"
    lucky.loc[mine, ["FTHG", "HST"]] = 6
    change = {w: market.strengths_at({**seasons, predict.CURRENT: lucky}, predict.CURRENT, lucky, price_weight=w)[2].attack["Hull"]
              - market.strengths_at(seasons, predict.CURRENT, now, price_weight=w)[2].attack["Hull"] for w in (0, market.PRICE_WEIGHT)}
    assert change[0] > change[market.PRICE_WEIGHT] > 0


def test_readme_table():
    readme = (predict.ROOT / "README.md").read_text(encoding="utf-8")
    for t in pd.read_csv(predict.RESULTS / "single_matches.csv").itertuples():
        loss = "" if pd.isna(t.log_loss) else f"{t.log_loss:.3f}"
        row = f"| {t.method} | {t.right:,} | {t.share:.1%} | {loss} |".replace("|  |", "| |")
        assert row in readme, row
