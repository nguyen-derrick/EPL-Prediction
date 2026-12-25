"""Every table row in the README must match the saved results."""

import pandas as pd

from charts import full, percent
from predict import RESULTS, ROOT

README = (ROOT / "README.md").read_text(encoding="utf-8")


def read(name, index):
    return pd.read_csv(RESULTS / name, index_col=index)


def test_this_season_table():
    table = read("forecast_2026-27.csv", "team")
    for team in [*table.index[:6], *table.index[-3:]]:
        t = table.loc[team]
        row = (f"| {full(team)} | {t.points_now:.0f} | {t.expected_points:.0f} | {t.low:.0f} to {t.high:.0f} "
               f"| {percent(t.title)} | {percent(t.top4)} | {percent(t.relegated)} |")
        assert row in README, row


def test_next_season_table():
    table = read("forecast_2027-28.csv", "team")
    for team in [*table.index[:6], "Promoted team"]:
        t = table.loc[team]
        name = "Each promoted team" if team == "Promoted team" else full(team)
        row = (f"| {name} | {t.points_if_in_league:.0f} | {t.low:.0f} to {t.high:.0f} "
               f"| {percent(t.title)} | {percent(t.top4)} |")
        assert row in README, row


def test_results_tables():
    table = pd.read_csv(RESULTS / "test_summary.csv")
    for t in table.itertuples():
        if t.method == "Every team gets the same":
            continue
        held = "" if pd.isna(t.in_range) else f"{t.in_range:.0%}"
        row = (f"| {t.method} | {t.average_miss:.1f} | {t.title_right:.0f} of {t.seasons} "
               f"| {t.top4_right:.1f} of 4 | {t.relegated_right:.1f} of 3 | {held} |").replace("|  |", "| |")
        assert row in README, row


def test_notebook_table():
    for name, t in read("notebook_2022-23_summary.csv", "method").iterrows():
        row = f"| {name} | {full(t.champion)} | {t.average_miss:.2f} | {t.top4_right:.0f} of 4 | {t.relegated_right:.0f} of 3 |"
        assert row in README, row
