"""The saved notebook must have run cleanly, and its write-up must match the results."""

import json

import pandas as pd

from charts import percent
from predict import RESULTS, ROOT

CELLS = json.loads((ROOT / "premier-league-forecast.ipynb").read_text(encoding="utf-8"))["cells"]
CODE = [c for c in CELLS if c["cell_type"] == "code"]
TEXT = "\n".join("".join(c["source"]) for c in CELLS if c["cell_type"] == "markdown")


def test_every_cell_ran_in_order_without_errors():
    assert [c["execution_count"] for c in CODE] == list(range(1, len(CODE) + 1))
    assert not [o for c in CODE for o in c["outputs"] if o["output_type"] == "error"]
    assert sum("image/png" in o.get("data", {}) for c in CODE for o in c["outputs"]) == 9


def test_write_up_matches_the_forecasts():
    now = pd.read_csv(RESULTS / "forecast_2026-27.csv", index_col="team")
    later = pd.read_csv(RESULTS / "forecast_2027-28.csv", index_col="team")
    for text in [
        f"Arsenal win it in {percent(now.title['Arsenal'])} of the seasons. Manchester City win {percent(now.title['Man City'])}",
        f"Ipswich are in the most trouble at {percent(now.relegated['Ipswich'])}",
        f"from {percent(now.title['Arsenal'])} this season to {percent(later.title['Arsenal'])}",
        f"Arsenal finish on about {now.expected_points['Arsenal']:.0f} points",
    ]:
        assert text in TEXT, text


def test_misses_match_the_tests():
    table = pd.read_csv(RESULTS / "test_summary.csv").set_index(["forecast", "method"]).average_miss
    assert f"average miss is {table['same season', 'Model']:.1f} points" in TEXT
    assert f"misses by {table['same season', 'Points per game carried on']:.1f}" in TEXT
    assert f"it misses by {table['next season', 'Model']:.1f}" in TEXT
