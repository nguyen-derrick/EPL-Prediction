"""Predict the final Premier League table.

    python predict.py                      forecast, test and draw charts
    python predict.py --as-of 2026-12-21   use only matches up to that date
    python predict.py --tune               show how the settings were chosen

The idea, in four steps:
  1. Give every team an attack and a defence strength from past matches.
  2. Turn the two strengths in a fixture into expected goals.
  3. Play every remaining fixture thousands of times with random goals.
  4. Count how often each team ends up with each result.

Match data: https://www.football-data.co.uk (downloaded into data/, not committed).
"""

import argparse
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

import charts

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
NOTEBOOK = ROOT / "premier-league-prediction-2022-2023-season.ipynb"
URL = "https://football-data.co.uk/mmz4281/{code}/E0.csv"

SEASONS = [f"{y:02d}{y + 1:02d}" for y in range(10, 27)]  # "1011" ... "2627"
CURRENT = SEASONS[-1]
RUNS = 20_000
SEED = 2026
CUT = 160  # the tests stand at this many matches played, like today's forecast

# Settings. All of them were chosen by `--tune` using matches up to May 2019 only.
TUNE_SEASONS = SEASONS[2:9]  # 2012-13 to 2018-19
TEST_SEASONS = SEASONS[9:16]  # 2019-20 to 2025-26
HISTORY = 4  # how many earlier seasons the model looks at
HALF_LIFE = 240  # a match this many days old counts half as much as one today
PENALTY = 0.5  # how firmly strengths are held near the average
SHOT_WEIGHT = 0.5  # 0 = goals only, 1 = shots on target only
NOISE_NOW = 0.10  # how wrong a strength may be for the rest of this season
CARRY_OVER = 0.93  # share of a team's gap to the average kept next season
NOISE_NEXT = 0.14  # extra change in strength between two seasons

# Points taken away by the league. The model predicts points won on the pitch.
DEDUCTIONS = {"2324": {"Everton": 8, "Nott'm Forest": 4}}


def season_name(code):
    return f"20{code[:2]}-{code[2:]}"


def previous(code, steps=1):
    return SEASONS[SEASONS.index(code) - steps]


# ---------------------------------------------------------------- match data


def download(refresh=True):
    """Fetch any missing season, and a fresh copy of the current one."""
    DATA.mkdir(exist_ok=True)
    for code in SEASONS:
        path = DATA / f"{code}.csv"
        if path.exists() and not (refresh and code == CURRENT):
            continue
        request = urllib.request.Request(
            URL.format(code=code), headers={"User-Agent": "epl-prediction"}
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                content = reply.read()
            if b"HomeTeam" not in content[:200]:
                raise OSError("the site did not return a results file")
            path.write_bytes(content)
        except OSError as error:
            if not path.exists():
                raise SystemExit(f"Could not download {season_name(code)}: {error}")
            print(f"Could not refresh {season_name(code)} ({error}); using the saved file")


def load_matches(as_of=None):
    """All seasons as {code: matches in date order}."""
    columns = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "HST", "AST"]
    seasons = {}
    for code in SEASONS:
        games = pd.read_csv(DATA / f"{code}.csv", encoding="latin-1", usecols=columns)
        games = games.dropna(subset=["HomeTeam", "FTHG", "FTAG"])
        games["Date"] = pd.to_datetime(games["Date"], dayfirst=True, format="mixed")
        games = games.sort_values("Date", kind="stable").reset_index(drop=True)
        if as_of is not None:
            games = games[games["Date"] <= pd.Timestamp(as_of)]
        seasons[code] = games
    return seasons


def make_table(games, deductions=None):
    """League table from match results, sorted by points, goal difference, goals."""
    home = pd.DataFrame({"team": games.HomeTeam, "gf": games.FTHG, "ga": games.FTAG})
    away = pd.DataFrame({"team": games.AwayTeam, "gf": games.FTAG, "ga": games.FTHG})
    rows = pd.concat([home, away])
    rows["points"] = np.select([rows.gf > rows.ga, rows.gf == rows.ga], [3, 1], 0)
    rows["played"] = 1
    table = rows.groupby("team")[["played", "points", "gf", "ga"]].sum().astype(int)
    table["gd"] = table.gf - table.ga
    for team, points in (deductions or {}).items():
        table.loc[team, "points"] -= points
    return table.sort_values(["points", "gd", "gf"], ascending=False)


def teams_in(games):
    return sorted(set(games.HomeTeam) | set(games.AwayTeam))


def promoted_teams(seasons, code):
    return sorted(set(teams_in(seasons[code])) - set(teams_in(seasons[previous(code)])))


# --------------------------------------------------------------- the model


def goals_and_shots(games, shot_weight):
    """Blend goals with shots on target, turned into goals at the average rate."""
    goals = np.r_[games.FTHG, games.FTAG].astype(float)
    shots = np.r_[games.HST, games.AST].astype(float)
    return (1 - shot_weight) * goals + shot_weight * shots * goals.sum() / shots.sum()


def fit_strengths(games, half_life=None, shot_weight=0.0, penalty=PENALTY, start=None, scored=None):
    """Poisson model: log(goals) = base + home edge + own attack - other side's defence.

    `start` gives the strength a team is held near when we know little about it
    (0 is an average team). `scored` replaces the goals to learn from: all home sides, then all away sides.
    Solved with Newton's method.
    """
    teams = teams_in(games)
    index = {team: i for i, team in enumerate(teams)}
    home, away = games.HomeTeam.map(index).to_numpy(), games.AwayTeam.map(index).to_numpy()
    n, m = len(teams), len(games)

    if scored is None:
        scored = goals_and_shots(games, shot_weight)

    # One row per team per match. Columns: base, home edge, attacks, defences.
    X = np.zeros((2 * m, 2 + 2 * n))
    row = np.arange(m)
    X[:, 0] = 1
    X[:m, 1] = 1
    X[row, 2 + home] = X[m + row, 2 + away] = 1
    X[row, 2 + n + away] = X[m + row, 2 + n + home] = -1

    weight = np.ones(2 * m)
    if half_life:
        age = (games.Date.max() - games.Date).dt.days.to_numpy()
        weight = np.tile(0.5 ** (age / half_life), 2)

    target = np.zeros(2 + 2 * n)
    for team, (attack, defence) in (start or {}).items():
        target[2 + index[team]], target[2 + n + index[team]] = attack, defence
    hold = np.r_[1e-6, 1e-6, np.full(2 * n, penalty)]

    beta = target.copy()
    for _ in range(50):
        rate = np.exp(X @ beta)
        slope = X.T @ (weight * (scored - rate)) - hold * (beta - target)
        curve = (X * (weight * rate)[:, None]).T @ X + np.diag(hold)
        step = np.linalg.solve(curve, slope)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    strengths = pd.DataFrame({"attack": beta[2 : 2 + n], "defence": beta[2 + n :]}, index=teams)
    return beta[0], beta[1], strengths


def centre(base, strengths, teams):
    """Rescale so that the average of these teams is 0."""
    strengths = strengths.loc[teams]
    middle = strengths.mean()
    return base + middle.attack - middle.defence, strengths - middle


def full_season_strengths(seasons, code):
    """How strong each team was over one finished season, on goals alone."""
    base, _, strengths = fit_strengths(seasons[code])
    return centre(base, strengths, strengths.index)[1]


def promoted_history(seasons, before):
    """Strength of every promoted team in the finished seasons before this one."""
    codes = SEASONS[1 : SEASONS.index(before)]
    return pd.concat(
        [full_season_strengths(seasons, c).loc[promoted_teams(seasons, c)] for c in codes],
        keys=codes,
    )


def strengths_at(seasons, code, played, half_life=HALF_LIFE, shot_weight=SHOT_WEIGHT, penalty=PENALTY):
    """Strengths of this season's 20 teams, using only `played` and earlier seasons."""
    first = max(0, SEASONS.index(code) - HISTORY)
    earlier = [seasons[c] for c in SEASONS[first : SEASONS.index(code)]]
    typical = promoted_history(seasons, code).mean()
    start = {team: tuple(typical) for team in promoted_teams(seasons, code)}
    base, edge, strengths = fit_strengths(
        pd.concat([*earlier, played]), half_life, shot_weight, penalty, start
    )
    base, strengths = centre(base, strengths, teams_in(seasons[code]))
    return base, edge, strengths


# -------------------------------------------------------------- simulation


def all_fixtures(n=20):
    pairs = np.array([(h, a) for h in range(n) for a in range(n) if h != a])
    return pairs[:, 0], pairs[:, 1]


def unplayed_fixtures(played, teams):
    """Every home and away pair that has not been played yet."""
    done = set(zip(played.HomeTeam, played.AwayTeam))
    home, away = all_fixtures(len(teams))
    keep = [(teams[h], teams[a]) not in done for h, a in zip(home, away)]
    return home[keep], away[keep]


def play(rng, base, edge, attack, defence, home, away, table=None):
    """Play the fixtures once per row of `attack`. Returns points and finishing places."""
    runs, n = attack.shape
    home_goals = rng.poisson(np.exp(base + edge + attack[:, home] - defence[:, away]))
    away_goals = rng.poisson(np.exp(base + attack[:, away] - defence[:, home]))
    is_home, is_away = np.eye(n)[home], np.eye(n)[away]

    draw = home_goals == away_goals
    points = (3 * (home_goals > away_goals) + draw) @ is_home
    points += (3 * (home_goals < away_goals) + draw) @ is_away
    scored = home_goals @ is_home + away_goals @ is_away
    conceded = away_goals @ is_home + home_goals @ is_away
    if table is not None:
        points, scored = points + table.points.to_numpy(), scored + table.gf.to_numpy()
        conceded = conceded + table.ga.to_numpy()

    # Points, then goal difference, then goals scored, then a coin toss.
    order = points * 1e6 + (scored - conceded) * 1e3 + scored + rng.random((runs, n)) * 0.5
    places = (-order).argsort(axis=1).argsort(axis=1) + 1
    return points, places


def summarise(points, places, teams):
    low, high = np.quantile(points, [0.1, 0.9], axis=0)
    return pd.DataFrame(
        {
            "expected_points": points.mean(axis=0),
            "low": low,
            "high": high,
            "title": (places == 1).mean(axis=0),
            "top4": (places <= 4).mean(axis=0),
            "relegated": (places >= 18).mean(axis=0),
        },
        index=pd.Index(teams, name="team"),
    )


def simulate_season(seasons, code, played, rng, runs=RUNS, noise=NOISE_NOW, **settings):
    """Finish this season `runs` times from the real table."""
    teams = teams_in(seasons[code])
    base, edge, strengths = strengths_at(seasons, code, played, **settings)
    table = make_table(played).loc[teams]
    # Strengths are estimates, so each run uses slightly different ones.
    attack = strengths.attack.to_numpy() + rng.normal(0, noise, (runs, 20))
    defence = strengths.defence.to_numpy() + rng.normal(0, noise, (runs, 20))
    home, away = unplayed_fixtures(played, teams)
    points, places = play(rng, base, edge, attack, defence, home, away, table)
    return {"teams": teams, "points": points, "places": places, "base": base, "edge": edge,
            "attack": attack, "defence": defence}


def simulate_next(now, history, rng, carry_over=CARRY_OVER, noise=NOISE_NEXT):
    """Play the following season once for each simulated end of this one.

    Columns 0-19 are this season's teams (NaN in runs where they went down) and
    columns 20-22 are the three promoted teams.
    """
    runs = len(now["points"])
    stay = np.argsort(now["places"], axis=1)[:, :17]  # the 17 best places in each run
    picks = rng.integers(len(history), size=(runs, 3))
    strengths = []
    for side in ("attack", "defence"):
        kept = np.take_along_axis(now[side], stay, axis=1)
        kept = carry_over * (kept - kept.mean(axis=1, keepdims=True))
        kept += rng.normal(0, noise, kept.shape)
        new = history[side].to_numpy()[picks]  # what past promoted teams really did
        # Promoted teams are measured against the whole league, whose average is 0.
        kept -= new.sum(axis=1, keepdims=True) / 17
        strengths.append(np.hstack([kept, new]))
    home, away = all_fixtures()
    points, places = play(rng, now["base"], now["edge"], *strengths, home, away)

    columns = np.hstack([stay, np.tile([20, 21, 22], (runs, 1))])
    wide_points, wide_places = np.full((2, runs, 23), np.nan)
    np.put_along_axis(wide_points, columns, points, axis=1)
    np.put_along_axis(wide_places, columns, places, axis=1)
    return wide_points, wide_places


def summarise_next(points, places, teams):
    """One row per current team, plus one row for a typical promoted team."""
    rows = {}
    for i, team in enumerate([*teams, "Promoted team"]):
        columns = [i] if i < 20 else [20, 21, 22]
        p, q = points[:, columns].ravel(), places[:, columns].ravel()
        inside = ~np.isnan(p)
        low, high = np.quantile(p[inside], [0.1, 0.9])
        rows[team] = {
            "in_league": inside.mean(),
            "points_if_in_league": p[inside].mean(),
            "low": low,
            "high": high,
            "title": (q == 1).mean(),
            "top4": (q <= 4).mean(),
            "relegated_if_in_league": (q[inside] >= 18).mean(),
        }
    return pd.DataFrame(rows).T.rename_axis("team")


# ------------------------------------------------------------------- tests


def picks_right(score, actual, count):
    """How many of our `count` highest scores are in `actual`. Ties share the credit."""
    score = score.round(9)
    line = score.nlargest(count).iloc[-1]
    sure, tied = score.index[score > line], score.index[score == line]
    share = (count - len(sure)) / len(tied)
    return sum(t in actual for t in sure) + share * sum(t in actual for t in tied)


def score_forecast(real, points, title=None, top4=None, relegated=None, low=None, high=None):
    """Compare one forecast with the real final table."""
    order = list(real.index)
    miss = (points - real.points).abs()
    row = {
        "average_miss": miss.mean(),
        "title_right": picks_right(points if title is None else title, order[:1], 1),
        "top4_right": picks_right(points if top4 is None else top4, order[:4], 4),
        "relegated_right": picks_right(-points if relegated is None else relegated, order[-3:], 3),
    }
    if low is not None:
        row["in_range"] = ((real.points >= low) & (real.points <= high)).mean()
    return row


def typical_promoted_points(seasons, before):
    codes = SEASONS[1 : SEASONS.index(before)]
    return np.mean(
        [make_table(seasons[c]).points.loc[promoted_teams(seasons, c)].mean() for c in codes]
    )


def test_this_season(seasons, code, runs=RUNS):
    """Stand after CUT matches of a past season and predict its final points."""
    played, real = seasons[code].iloc[:CUT], make_table(seasons[code])

    def score_model(**settings):
        result = simulate_season(seasons, code, played, np.random.default_rng(SEED), runs, **settings)
        model = summarise(result["points"], result["places"], result["teams"]).loc[real.index]
        return score_forecast(real, model.expected_points, model.title, model.top4,
                              model.relegated, model.low, model.high)

    now = make_table(played).loc[real.index]
    last = make_table(seasons[previous(code)]).points
    return {
        "Model": score_model(),
        "Model without shots on target": score_model(shot_weight=0),
        "Points per game carried on": score_forecast(real, now.points / now.played * 38),
        "Last season's points repeated": score_forecast(
            real, last.reindex(real.index).fillna(typical_promoted_points(seasons, code))),
    }


def test_next_season(seasons, code, runs=RUNS):
    """Stand after CUT matches of a past season and predict the season after it.

    Every method is scored on the 20 teams that really played, and every method
    treats the three promoted teams as unknown.
    """
    following = SEASONS[SEASONS.index(code) + 1]
    played, real = seasons[code].iloc[:CUT], make_table(seasons[following])
    rng = np.random.default_rng(SEED)
    result = simulate_season(seasons, code, played, rng, runs)
    points, places = simulate_next(result, promoted_history(seasons, code), rng)
    model = summarise_next(points, places, result["teams"])
    new = promoted_teams(seasons, following)
    model = model.loc[["Promoted team" if t in new else t for t in real.index]]
    model.index = real.index

    typical = typical_promoted_points(seasons, code)
    now, last = make_table(played), make_table(seasons[previous(code)]).points

    def fill(known):
        known = known.drop([t for t in new if t in known.index])
        return known.reindex(real.index).fillna(typical)

    return {
        "Model": score_forecast(real, model.points_if_in_league, model.title, model.top4,
                                model.relegated_if_in_league, model.low, model.high),
        "Points per game carried on": score_forecast(real, fill(now.points / now.played * 38)),
        "Last season's points repeated": score_forecast(real, fill(last)),
        "Every team gets the same": score_forecast(
            real, pd.Series(make_table(seasons[previous(code)]).points.mean(), real.index)),
    }


def run_tests(seasons, codes=TEST_SEASONS, runs=RUNS):
    rows = []
    for code in codes:
        for method, row in test_this_season(seasons, code, runs).items():
            rows.append({"forecast": "same season", "season": season_name(code), "method": method, **row})
    for code in codes[:-1]:
        for method, row in test_next_season(seasons, code, runs).items():
            following = SEASONS[SEASONS.index(code) + 1]
            rows.append({"forecast": "next season", "season": season_name(following), "method": method, **row})
    detail = pd.DataFrame(rows)
    groups = detail.groupby(["forecast", "method"], sort=False)
    summary = groups.mean(numeric_only=True)
    summary.insert(0, "seasons", groups.size())
    summary["title_right"] = groups.title_right.sum()  # a count, not an average
    return detail, summary.reset_index()


# ------------------------------------------------- the original 2022-23 work

NOTEBOOK_NAMES = {
    "Manchester City": "Man City", "Manchester United": "Man United",
    "Newcastle United": "Newcastle", "Tottenham Hotspur": "Tottenham",
    "Brighton and Hove Albion": "Brighton", "Leeds United": "Leeds",
    "Leicester City": "Leicester", "West Ham United": "West Ham",
    "Nottingham Forest": "Nott'm Forest", "Wolverhampton Wanderers": "Wolves",
}
NOTEBOOK_MODELS = {"XGB": "XGBoost", "AdaBoost": "AdaBoost", "Random Forest": "Random Forest"}
NOTEBOOK_DATE = "2022-11-13"  # its points column matches the real table on this day


def notebook_predictions():
    """Read the predicted points saved in the notebook's own outputs."""
    found = {}
    for cell in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
        for output in cell.get("outputs", []):
            text = "".join(output.get("data", {}).get("text/plain", []))
            header = re.match(r"\s*Team\s+Season\s+Predicted Points (.+?)\s*\n", text)
            if header:
                rows = re.findall(r"^\d+\s+(\S.*?)\s+2022\s+(\d+)\s*$", text, re.M)
                found[NOTEBOOK_MODELS[header[1]]] = {
                    NOTEBOOK_NAMES.get(team, team): int(points) for team, points in rows}
    return pd.DataFrame(found)


def score_notebook(seasons):
    """Compare the notebook, and today's model on the same day, with the real table."""
    games = seasons["2223"]
    real, played = make_table(games), games[games.Date <= NOTEBOOK_DATE]
    result = simulate_season(seasons, "2223", played, np.random.default_rng(SEED))
    new = summarise(result["points"], result["places"], result["teams"])
    now = make_table(played)

    teams = notebook_predictions().loc[real.index]
    teams["Current model"] = new.expected_points
    teams["Points per game carried on"] = now.points / now.played * 38
    summary = pd.DataFrame(
        {name: {**score_forecast(real, teams[name]), "champion": teams[name].idxmax()} for name in teams}
    ).T.rename_axis("method")
    summary.loc["Current model", "city_title_chance"] = new.title["Man City"]
    summary.loc["Current model", "arsenal_title_chance"] = new.title["Arsenal"]
    teams.insert(0, "real_points", real.points)
    return teams.rename_axis("team"), summary


# ---------------------------------------------------- choosing the settings


def expected_points(seasons, code, **settings):
    """Final points without simulation: add up the chances in each unplayed match."""
    played = seasons[code].iloc[:CUT]
    teams = teams_in(seasons[code])
    base, edge, strengths = strengths_at(seasons, code, played, **settings)
    attack, defence = strengths.attack.to_numpy(), strengths.defence.to_numpy()
    home, away = unplayed_fixtures(played, teams)
    k = np.arange(16)
    factorial = np.cumprod(np.r_[1.0, k[1:]])

    def chances(rate):
        return rate[:, None] ** k * np.exp(-rate[:, None]) / factorial

    h = chances(np.exp(base + edge + attack[home] - defence[away]))
    a = chances(np.exp(base + attack[away] - defence[home]))
    draw = (h * a).sum(axis=1)
    home_win = (h[:, 1:] * a.cumsum(axis=1)[:, :-1]).sum(axis=1)
    points = make_table(played).points.loc[teams].to_numpy(dtype=float)
    points += np.bincount(home, 3 * home_win + draw, 20)
    points += np.bincount(away, 3 * (1 - home_win - draw) + draw, 20)
    return pd.Series(points, teams)


def tune(seasons):
    """Pick every setting using matches up to May 2019. Prints the values to copy above."""
    real = {c: make_table(seasons[c]).points for c in TUNE_SEASONS}
    rows = []
    for half_life in (120, 180, 240, 365, 730):
        for penalty in (0.5, 1, 3, 6):
            for shot_weight in (0, 0.25, 0.5, 0.75, 1):
                chosen = dict(half_life=half_life, penalty=penalty, shot_weight=shot_weight)
                miss = [(expected_points(seasons, c, **chosen) - real[c]).abs().mean() for c in TUNE_SEASONS]
                rows.append({**chosen, "average_miss": np.mean(miss)})
    grid = pd.DataFrame(rows).sort_values("average_miss")
    print("Best settings on 2012-13 to 2018-19:\n", grid.head(5).to_string(index=False))
    print("Best for each shot weight:\n", grid.groupby("shot_weight").average_miss.min())

    # How much of a gap to the average lasts until the next season?
    before, after = [], []
    for code, following in zip(TUNE_SEASONS, TUNE_SEASONS[1:]):
        _, _, old = strengths_at(seasons, code, seasons[code].iloc[:CUT])
        new = full_season_strengths(seasons, following)
        both = [t for t in old.index if t in new.index]
        before.append((old.loc[both] - old.loc[both].mean()).to_numpy().ravel())
        after.append((new.loc[both] - new.loc[both].mean()).to_numpy().ravel())
    before, after = np.concatenate(before), np.concatenate(after)
    carry_over = before @ after / (before @ before)
    print(f"Share of the gap to the average kept next season: {carry_over:.3f}")

    # How uncertain must strengths be for the 80% range to hold 80% of the time?
    ranges_held = []
    for label, codes in (("NOISE_NOW", TUNE_SEASONS), ("NOISE_NEXT", TUNE_SEASONS[:-1])):
        for noise in np.arange(0, 0.25, 0.02):
            held = []
            for code in codes:
                rng = np.random.default_rng(SEED)
                played = seasons[code].iloc[:CUT]
                now = simulate_season(seasons, code, played, rng, 4000,
                                      noise if label == "NOISE_NOW" else NOISE_NOW)
                if label == "NOISE_NOW":
                    actual = real[code]
                    ranges = summarise(now["points"], now["places"], now["teams"]).loc[actual.index]
                else:
                    following = SEASONS[SEASONS.index(code) + 1]
                    points, places = simulate_next(now, promoted_history(seasons, code), rng, carry_over, noise)
                    actual, new = real[following], promoted_teams(seasons, following)
                    ranges = summarise_next(points, places, now["teams"])
                    ranges = ranges.loc[["Promoted team" if t in new else t for t in actual.index]]
                    ranges.index = actual.index
                held.append(((actual >= ranges.low) & (actual <= ranges.high)).mean())
            ranges_held.append({"setting": label, "noise": noise, "range_held": np.mean(held)})
    ranges_held = pd.DataFrame(ranges_held)
    print(ranges_held.to_string(index=False))
    grid.round(4).to_csv(RESULTS / "tuning.csv", index=False)
    ranges_held.round(4).to_csv(RESULTS / "tuning_ranges.csv", index=False)


# --------------------------------------------------------------------- main


def forecast(seasons, runs=RUNS):
    """This season and the next one, from the real table as it stands."""
    rng = np.random.default_rng(SEED)
    played = seasons[CURRENT]
    now = simulate_season(seasons, CURRENT, played, rng, runs)
    this_season = summarise(now["points"], now["places"], now["teams"])
    table = make_table(played)
    this_season.insert(0, "points_now", table.points)
    this_season.insert(0, "played", table.played)
    this_season = this_season.sort_values("expected_points", ascending=False)

    points, places = simulate_next(now, promoted_history(seasons, CURRENT), rng)
    next_season = summarise_next(points, places, now["teams"])
    return this_season, next_season.sort_values("points_if_in_league", ascending=False)


def main():
    parser = argparse.ArgumentParser(description="Predict the final Premier League table.")
    parser.add_argument("--as-of", help="ignore matches after this date, for example 2026-12-21")
    parser.add_argument("--no-refresh", action="store_true", help="do not fetch new results")
    parser.add_argument("--tune", action="store_true", help="show how the settings were chosen")
    options = parser.parse_args()

    download(refresh=not options.no_refresh)
    seasons = load_matches(options.as_of)
    RESULTS.mkdir(exist_ok=True)
    if options.tune:
        tune(seasons)
        return

    this_season, next_season = forecast(seasons)
    detail, summary = run_tests(seasons)
    notebook, notebook_summary = score_notebook(seasons)
    info = pd.Series({
        "matches_up_to": seasons[CURRENT].Date.max().date(),
        "matches_played": len(seasons[CURRENT]),
        "matches_left": 380 - len(seasons[CURRENT]),
        "runs": RUNS,
        "seed": SEED,
    }, name="value").rename_axis("item")

    this_season.round(4).to_csv(RESULTS / "forecast_2026-27.csv")
    next_season.round(4).to_csv(RESULTS / "forecast_2027-28.csv")
    detail.round(4).to_csv(RESULTS / "test_by_season.csv", index=False)
    summary.round(4).to_csv(RESULTS / "test_summary.csv", index=False)
    notebook.round(1).to_csv(RESULTS / "notebook_2022-23.csv")
    notebook_summary.to_csv(RESULTS / "notebook_2022-23_summary.csv", float_format="%.4f")
    info.to_csv(RESULTS / "run_info.csv")

    charts.draw_all()

    print(this_season.round(3).to_string(), next_season.round(3).to_string(),
          summary.round(3).to_string(index=False), sep="\n\n")
    print(f"\nSaved tables to {RESULTS} and charts to {charts.IMAGES}")


if __name__ == "__main__":
    main()
