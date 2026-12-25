"""Draw the charts in docs/images/ from the saved tables in results/."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
IMAGES = ROOT / "docs" / "images"

BLUE, PALE_BLUE, ORANGE, AQUA = "#257de0", "#b6d5f8", "#f47230", "#00b894"
GREY, GRID, INK, SOFT_INK = "#a3a3a3", "#e6e6e6", "#191919", "#666666"
FULL_NAMES = {"Nott'm Forest": "Nottingham Forest", "Man City": "Manchester City",
              "Man United": "Manchester United"}

plt.rcParams.update({
    "font.size": 10.5, "text.color": INK, "axes.labelcolor": SOFT_INK, "axes.edgecolor": GRID,
    "xtick.color": SOFT_INK, "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
})


def full(team):
    return FULL_NAMES.get(team, team)


def percent(chance):
    """A chance as text. Never says 0% or 100% for something that is only very likely."""
    if chance < 0.01:
        return "<1%"
    if chance > 0.99:
        return ">99%"
    return f"{chance:.0%}"


def run_date():
    info = pd.read_csv(RESULTS / "run_info.csv", index_col="item").value
    day = pd.Timestamp(info.matches_up_to)
    return f"{day:%B} {day.day}, {day.year}"


def heading(fig, title, subtitle):
    height = fig.get_figheight()
    fig.text(0.02, 1 - 0.18 / height, title, fontsize=15, fontweight="bold", va="top")
    fig.text(0.02, 1 - 0.50 / height, subtitle, fontsize=10.5, color=SOFT_INK, va="top")


def save(fig, name):
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / name, dpi=200, facecolor="white")
    plt.close(fig)


def range_chart(table, points, title, subtitle, side_label, side_text, name, marks=None):
    """One row per team: a pale bar for the likely range and a dot for expected points."""
    fig, ax = plt.subplots(figsize=(8.3, 1.9 + 0.31 * len(table)))
    top = 1 - 1.3 / fig.get_figheight()
    fig.subplots_adjust(left=0.215, right=0.87, top=top, bottom=0.62 / fig.get_figheight())
    rows = np.arange(len(table))
    ax.barh(rows, table.high - table.low, left=table.low, height=0.36, color=PALE_BLUE)
    ax.plot(table[points], rows, "o", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=1.5)
    keys = [Line2D([], [], color=PALE_BLUE, linewidth=8, label="Likely range (middle 80%)"),
            Line2D([], [], marker="o", color=BLUE, linestyle="", markersize=8, label="Expected points")]
    if marks is not None:
        ax.plot(marks, rows, "|", color=INK, markersize=10, markeredgewidth=1.8)
        keys.append(Line2D([], [], marker="|", color=INK, linestyle="", markersize=10,
                           markeredgewidth=1.8, label="Points now"))
    ax.set_yticks(rows, [full(t) for t in table.index])
    ax.set_ylim(len(table) - 0.4, -0.6)
    ax.set_xlim(0 if marks is not None else 10, 100)
    ax.set_xlabel("Points at the end of the season")
    ax.grid(axis="x")
    ax.text(1.09, 1.012, side_label, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=9.5, color=SOFT_INK, linespacing=1.1)
    for row, text in zip(rows, side_text):
        ax.text(1.09, row, text, transform=ax.get_yaxis_transform(), ha="center", va="center")
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.01, 1 - 0.72 / fig.get_figheight()),
               ncols=3, handletextpad=0.6, columnspacing=1.8)
    heading(fig, title, subtitle)
    save(fig, name)


def draw_this_season():
    table = pd.read_csv(RESULTS / "forecast_2026-27.csv", index_col="team")
    range_chart(
        table, "expected_points", "Predicted final table, 2026-27",
        f"Based on matches up to {run_date()}", "Expected\npoints",
        [f"{p:.0f}" for p in table.expected_points], "forecast-2026-27.png", marks=table.points_now)


def draw_next_season():
    table = pd.read_csv(RESULTS / "forecast_2027-28.csv", index_col="team")
    names = [t if t != "Promoted team" else "Any promoted team" for t in table.index]
    table.index = names
    range_chart(
        table, "points_if_in_league", "Early look at 2027-28, much less certain",
        f"Points for each team if it is in the league. Matches up to {run_date()}",
        "Chance of being\nin the league",
        ["" if t == "Any promoted team" else percent(c) for t, c in table.in_league.items()],
        "forecast-2027-28.png")


def draw_chances():
    table = pd.read_csv(RESULTS / "forecast_2026-27.csv", index_col="team")
    fig, axes = plt.subplots(1, 3, figsize=(8.3, 7.6), sharey=True)
    fig.subplots_adjust(left=0.215, right=0.97, top=0.865, bottom=0.03, wspace=0.12)
    rows = np.arange(len(table))
    for ax, column, label, colour in zip(
        axes, ["title", "top4", "relegated"], ["Win the title", "Finish in the top 4", "Go down"],
        [BLUE, BLUE, ORANGE],
    ):
        ax.barh(rows, table[column], height=0.6, color=colour)
        for row, chance in zip(rows, table[column]):
            faint = chance < 0.01
            ax.text(chance + 0.03, row, percent(chance), va="center",
                    color=GREY if faint else INK, fontsize=9 if faint else 10.5)
        ax.set_title(label, loc="left", fontsize=11.5, fontweight="bold")
        ax.set_xlim(0, 1.25)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.axvline(0, color=GRID, linewidth=1)
    axes[0].set_yticks(rows, [full(t) for t in table.index])
    axes[0].set_ylim(len(table) - 0.4, -0.6)
    heading(fig, "Title, top 4 and relegation chances, 2026-27", f"Based on matches up to {run_date()}")
    save(fig, "chances-2026-27.png")


def draw_tests():
    table = pd.read_csv(RESULTS / "test_summary.csv")
    methods = {"Model": BLUE, "Points per game carried on": ORANGE,
               "Last season's points repeated": AQUA, "Every team gets the same": GREY}
    fig, axes = plt.subplots(2, 2, figsize=(8.3, 6.4))
    fig.subplots_adjust(left=0.05, right=0.98, top=0.765, bottom=0.06, hspace=0.34, wspace=0.12)
    for side, (forecast, label) in enumerate([
        ("same season", "Rest of the same season"), ("next season", "The season after")]):
        rows = table[table.forecast == forecast].set_index("method")
        seasons = int(rows.seasons.iloc[0])
        used = [m for m in methods if m in rows.index]
        ax = axes[0, side]
        ax.bar(range(len(used)), rows.average_miss[used], width=0.5, color=[methods[m] for m in used])
        for x, m in enumerate(used):
            ax.text(x, rows.average_miss[m] + 0.3, f"{rows.average_miss[m]:.1f}", ha="center")
        ax.set_xlim(-0.6, 3.6)
        ax.set_ylim(0, 16)
        ax.set_title(f"{label} ({seasons} seasons)\nAverage miss in points, lower is better",
                     loc="left", fontsize=10.5, linespacing=1.4)
        ax.set_xticks([])

        ax, width = axes[1, side], 0.25
        columns = {"title_right": ("Champion", seasons), "top4_right": ("Top 4", 4), "relegated_right": ("Relegated", 3)}
        for i, m in enumerate(list(methods)[:3]):
            shares = [rows.loc[m, c] / most for c, (_, most) in columns.items()]
            x = np.arange(3) + (i - 1) * (width + 0.02)
            ax.bar(x, shares, width=width, color=methods[m])
            for at, share in zip(x, shares):
                ax.text(at, share + 0.02, f"{share:.0%}", ha="center", fontsize=9.5)
        ax.set_xticks(range(3), [name for name, _ in columns.values()])
        ax.tick_params(axis="x", labelcolor=INK)
        ax.set_ylim(0, 1.12)
        ax.set_title("Share of picks that were right, higher is better", loc="left", fontsize=10.5)
    for ax in axes.flat:
        ax.set_yticks([])
    keys = [plt.Rectangle((0, 0), 1, 1, color=c, label=m) for m, c in methods.items()]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.01, 0.9), ncols=4, fontsize=9.5,
               handlelength=1, handletextpad=0.5, columnspacing=1.3)
    heading(fig, "How the model did against simple guesses",
            "Each test stands after 160 matches of a past season and predicts from there")
    save(fig, "test-results.png")


def draw_notebook():
    table = pd.read_csv(RESULTS / "notebook_2022-23.csv", index_col="team")
    guesses = table[["XGBoost", "AdaBoost", "Random Forest"]]
    fig, ax = plt.subplots(figsize=(8.3, 7.9))
    fig.subplots_adjust(left=0.215, right=0.97, top=0.845, bottom=0.08)
    rows = np.arange(len(table))
    ax.hlines(rows, guesses.min(axis=1).clip(upper=table.real_points),
              guesses.max(axis=1).clip(lower=table.real_points), color=GRID, linewidth=2.5, zorder=1)
    for column in guesses:
        ax.plot(guesses[column], rows, "o", color=BLUE, markersize=7, markeredgecolor="white", markeredgewidth=1)
    ax.plot(table.real_points, rows, "D", color=ORANGE, markersize=8, markeredgecolor="white", markeredgewidth=1.2)
    ax.set_yticks(rows, [full(t) for t in table.index])
    ax.set_ylim(len(table) - 0.4, -0.6)
    ax.set_xlim(20, 102)
    ax.set_xlabel("Points at the end of the season")
    ax.grid(axis="x")
    keys = [Line2D([], [], marker="D", color=ORANGE, linestyle="", markersize=8, label="Real points"),
            Line2D([], [], marker="o", color=BLUE, linestyle="", markersize=7,
                   label="Notebook predictions (one dot for each of 3 models)")]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.01, 0.91), ncols=2, handletextpad=0.4)
    heading(fig, "The 2022-23 notebook against what happened", "Predictions used results up to November 13, 2022. Teams in real finishing order")
    save(fig, "notebook-2022-23.png")


def draw_race(race, subtitle):
    """Points after each match. `race` has one row per match and one column per team."""
    colours = [BLUE, ORANGE, AQUA, "#8e44ad"]
    fig, ax = plt.subplots(figsize=(8.3, 5.2))
    fig.subplots_adjust(left=0.085, right=0.755, top=0.84, bottom=0.11)
    last = race.iloc[-1].sort_values()
    heights = last.to_numpy(dtype=float)
    for i in range(1, len(heights)):  # keep the names from touching
        heights[i] = max(heights[i], heights[i - 1] + 1.9)
    for team, height in zip(last.index, heights):
        colour = colours[list(race.columns).index(team)] if team in race.columns[:4] else GREY
        ax.plot(race.index, race[team], color=colour, linewidth=2.6 if colour != GREY else 1.8)
        ax.text(race.index[-1] + 0.35, height, f"{full(team)}  {last[team]:.0f}", va="center",
                color=colour if colour != GREY else SOFT_INK, fontweight="bold")
    ax.set_xlim(1, race.index[-1])
    ax.set_ylim(0, None)
    ax.set_xticks(range(2, race.index[-1] + 1, 2))
    ax.set_xlabel("Matches played")
    ax.set_ylabel("Points", color=SOFT_INK)
    ax.grid(axis="y")
    heading(fig, "The race so far, 2026-27", subtitle)
    save(fig, "race-2026-27.png")


def draw_strengths(strengths):
    """Attack against defence. The best teams are at the top right."""
    fig, ax = plt.subplots(figsize=(8.3, 6.6))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.87, bottom=0.09)
    ax.axhline(0, color=GRID, linewidth=1.4)
    ax.axvline(0, color=GRID, linewidth=1.4)
    ax.plot(strengths.attack, strengths.defence, "o", color=BLUE, markersize=9, markeredgecolor="white", markeredgewidth=1.4)
    fig.canvas.draw()
    taken = []
    for team, row in strengths.sort_values("attack", ascending=False).iterrows():
        # Try each side of the dot, and keep the first spot that covers nothing.
        for x, y, ha, va in [(8, 0, "left", "center"), (-8, 0, "right", "center"), (0, 9, "center", "bottom"),
                             (0, -9, "center", "top"), (8, 9, "left", "bottom"), (8, -9, "left", "top"),
                             (-8, 9, "right", "bottom"), (-8, -9, "right", "top")]:
            label = ax.annotate(full(team), (row.attack, row.defence), (x, y), textcoords="offset points",
                                ha=ha, va=va, fontsize=9.8)
            box = label.get_window_extent()
            dots = ax.transData.transform(strengths[["attack", "defence"]])
            clear = not any(box.overlaps(t) for t in taken) and not any(
                box.x0 - 6 < dx < box.x1 + 6 and box.y0 - 6 < dy < box.y1 + 6 for dx, dy in dots)
            inside = ax.get_window_extent().x0 < box.x0 and box.x1 < ax.get_window_extent().x1
            if clear and inside:
                break
            label.remove()
        else:
            label = ax.annotate(full(team), (row.attack, row.defence), (8, 0), textcoords="offset points", va="center", fontsize=9.8)
            box = label.get_window_extent()
        taken.append(box)
    ax.set_xlabel("Attack: further right scores more")
    ax.set_ylabel("Defence: higher up concedes less", color=SOFT_INK)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["bottom"].set_visible(False)
    heading(fig, "How strong the model thinks each team is", "The lines cross at the league average")
    save(fig, "strengths-2026-27.png")


def draw_scores(scores):
    """The 2022-23 notebook's own score for each of its seven models."""
    scores = scores.sort_values()
    best = scores.index[-3:]
    fig, ax = plt.subplots(figsize=(8.3, 3.9))
    fig.subplots_adjust(left=0.235, right=0.95, top=0.79, bottom=0.04)
    ax.barh(range(len(scores)), scores, height=0.58, color=[BLUE if m in best else PALE_BLUE for m in scores.index])
    for row, score in enumerate(scores):
        ax.text(score + 1, row, f"{score:.0f}%", va="center")
    ax.set_yticks(range(len(scores)), scores.index)
    ax.set_xlim(0, 105)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    heading(fig, "How well seven models fit past seasons", "R-squared from the 2022-23 notebook. The three in dark blue made the forecast")
    save(fig, "scores-2022-23.png")


def draw_all():
    draw_this_season()
    draw_chances()
    draw_next_season()
    draw_tests()
    draw_notebook()


if __name__ == "__main__":
    draw_all()
