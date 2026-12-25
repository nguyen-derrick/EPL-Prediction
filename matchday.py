"""Predict one round of matches: win chances, scores and scorers.

    python matchday.py 17            predict round 17 and save results/round-17.json
    python matchday.py --test        test single matches and scorers on past seasons

Team strengths come from predict.py. Player goals, chances (xG), minutes and injuries come from
the official Fantasy Premier League site. Nothing here knows the lineups.
"""

import argparse
import json
import math
import urllib.request

import numpy as np
import pandas as pd

import predict

FPL = "https://fantasy.premierleague.com/api/"
LAST_SEASON = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data/2025-26/gws/merged_gw.csv"
NAMES = {"Man Utd": "Man United", "Spurs": "Tottenham", "Hull City": "Hull", "Ipswich Town": "Ipswich", "Coventry City": "Coventry"}
GOALS = np.arange(13)
FACTORIAL = np.array([math.factorial(k) for k in GOALS], dtype=float)
TYPICAL = 0.03  # a typical player's share of a team's goals per match, worth two matches of evidence


def fetch(path):
    with urllib.request.urlopen(FPL + path, timeout=30) as reply:
        return json.load(reply)


def goal_chances(expected):
    """Chance of 0, 1, 2... goals, for each expected number of goals."""
    return np.exp(-expected)[..., None] * expected[..., None] ** GOALS / FACTORIAL


def match(base, edge, strengths, home, away, runs=20_000, seed=1):
    """Chance of every score, allowing for strengths being estimates. Rows are home goals."""
    noise = np.random.default_rng(seed).normal(0, predict.NOISE_NOW, (4, runs))
    attack, defence = strengths.attack, strengths.defence
    home_goals = np.exp(base + edge + attack[home] + noise[0] - defence[away] - noise[1])
    away_goals = np.exp(base + attack[away] + noise[2] - defence[home] - noise[3])
    scores = (goal_chances(home_goals)[:, :, None] * goal_chances(away_goals)[:, None, :]).mean(axis=0)
    return scores, home_goals.mean(), away_goals.mean()


def results(scores):
    """Chance of a home win, a draw and an away win."""
    return np.array([np.tril(scores, -1).sum(), np.trace(scores), np.triu(scores, 1).sum()])


def whole_percents(chances):
    """Percentages that add up to exactly 100."""
    exact = np.asarray(chances) * 100
    whole = np.floor(exact).astype(int)
    for i in np.argsort(whole - exact)[: 100 - whole.sum()]:
        whole[i] += 1
    return [int(w) for w in whole]


def share_per_90(xg, team_xg, matches, minutes):
    """A player's share of the team's goals for each 90 minutes, pulled toward typical when there is little to go on."""
    return (xg / team_xg * matches + TYPICAL * 2) / (minutes / 90 + 2)


def to_score(team_goals, share, minutes):
    return 1 - np.exp(-team_goals * share * np.minimum(minutes, 88) / 90)


def players(rounds):
    """Everyone's season so far, with average minutes over the last five rounds."""
    data = fetch("bootstrap-static/")
    teams = {t["id"]: NAMES.get(t["name"], t["name"]) for t in data["teams"]}
    table = pd.DataFrame(data["elements"])
    table["team"], table["xg"] = table.team.map(teams), table.expected_goals.astype(float)
    recent = {}
    for number in range(max(1, rounds - 4), rounds + 1):
        for e in fetch(f"event/{number}/live/")["elements"]:
            recent[e["id"]] = recent.get(e["id"], 0) + e["stats"]["minutes"] / 5
    table["recent"] = table.id.map(recent).fillna(0)
    table["share"] = share_per_90(table.xg, table.groupby("team").xg.transform("sum"), rounds, table.minutes)
    return table, teams


def predict_round(number, as_of=None):
    seasons = predict.load_matches(as_of)
    base, edge, strengths = predict.strengths_at(seasons, predict.CURRENT, seasons[predict.CURRENT])
    table, teams = players(number - 1)
    out = []
    fixtures = [f for f in fetch("fixtures/") if f["event"] == number]
    for f in sorted(fixtures, key=lambda f: (f["kickoff_time"], f["id"])):
        home, away = teams[f["team_h"]], teams[f["team_a"]]
        scores, home_goals, away_goals = match(base, edge, strengths, home, away)
        best = sorted(((scores[i, j], i, j) for i in range(7) for j in range(7)), reverse=True)[:3]
        scorers = []
        for team, goals in ((home, home_goals), (away, away_goals)):
            fit = table[(table.team == team) & (table.element_type > 1) & (table.recent >= 45) & ~table.status.isin(["i", "s", "u", "n"])]
            fit = fit.assign(chance=to_score(goals, fit.share, fit.recent)).sort_values("chance", ascending=False)
            scorers += [{"name": p.web_name, "team": team, "chance": round(float(p.chance), 3), "goals": int(p.goals_scored),
                         "doubt": p.status != "a"} for p in fit.head(3).itertuples()]
        out.append({
            "kick": f["kickoff_time"], "home": home, "away": away, "win": whole_percents(results(scores)),
            "goals": [round(float(home_goals), 1), round(float(away_goals), 1)],
            "scores": [{"s": f"{i}-{j}", "chance": round(float(c), 3)} for c, i, j in best],
            "both": round(float(scores[1:, 1:].sum()), 2),
            "over": round(float(1 - sum(scores[i, j] for i in range(3) for j in range(3 - i))), 2),
            "scorers": sorted(scorers, key=lambda s: -s["chance"])[:4],
        })
    return out


def test_matches():
    """Stand after 160 matches of each test season and predict every match left, one by one."""
    seasons, rows = predict.load_matches(), []
    for code in predict.TEST_SEASONS:
        games = seasons[code]
        now = predict.strengths_at(seasons, code, games.iloc[: predict.CUT])
        for g in games.iloc[predict.CUT :].itertuples():
            chances = results(match(*now, g.HomeTeam, g.AwayTeam, runs=300)[0])
            rows.append([*chances, 0 if g.FTHG > g.FTAG else 1 if g.FTHG == g.FTAG else 2])
    table = np.array(rows)
    chances, real = table[:, :3], table[:, 3].astype(int)
    right = chances.argmax(axis=1) == real
    print(f"{len(real):,} matches: picked {right.mean():.0%} right. Always picking the home team: {(real == 0).mean():.0%}")
    level = pd.cut(chances.max(axis=1), [0, 0.45, 0.55, 0.65, 1])
    print(pd.DataFrame({"said": chances.max(axis=1), "happened": right}).groupby(level, observed=True).agg(["mean", "size"]).round(2))


def test_scorers():
    """Go through rounds 17 to 38 of 2025-26, using only earlier rounds each time."""
    data = pd.read_csv(LAST_SEASON)
    data["team"] = data.team.replace(NAMES)
    data["date"] = pd.to_datetime(data.kickoff_time).dt.tz_localize(None)
    data = data[data.position != "GK"]
    sides, seasons, rows = data.groupby("fixture").team.unique(), predict.load_matches(), []
    for number in range(17, 39):
        round_ = data[data.GW == number]
        start = round_.date.min().normalize()
        before = data[data.date < start]
        games = seasons["2526"]
        base, edge, strengths = predict.strengths_at(seasons, "2526", games[games.Date < start])
        club = before.sort_values("GW").groupby("element").team.last()
        season = before.groupby(["team", "element"])[["minutes", "expected_goals"]].sum().reset_index()
        team_xg, played = season.groupby("team").expected_goals.sum(), before.groupby("team").GW.nunique()
        season = season[season.team == season.element.map(club)].set_index("element")
        recent = before[before.GW > before.GW.max() - 5].groupby("element").minutes.sum() / 5
        for p in round_[round_.minutes > 0].itertuples():
            other = [t for t in sides[p.fixture] if t != p.team]
            if not other or p.element not in season.index or recent.get(p.element, 0) < 30:
                continue
            s = season.loc[p.element]
            goals = np.exp(base + edge * p.was_home + strengths.attack[p.team] - strengths.defence[other[0]])
            share = share_per_90(s.expected_goals, team_xg[p.team], played[p.team], s.minutes)
            rows.append((to_score(goals, share, recent[p.element]), p.goals_scored > 0))
    table = pd.DataFrame(rows, columns=["said", "scored"])
    print(f"\n{len(table):,} player matches in 2025-26")
    print(table.groupby(pd.cut(table.said, [0, 0.05, 0.1, 0.2, 0.3, 0.4, 1]), observed=True).agg(said=("said", "mean"), happened=("scored", "mean"), size=("scored", "size")).round(3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict one round of Premier League matches.")
    parser.add_argument("round", type=int, nargs="?")
    parser.add_argument("--as-of", help="ignore matches after this date")
    parser.add_argument("--test", action="store_true")
    options = parser.parse_args()
    predict.download(refresh=not options.test)
    if options.test:
        test_matches()
        test_scorers()
    else:
        found = predict_round(options.round, options.as_of)
        (predict.RESULTS / f"round-{options.round}.json").write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
        for m in found:
            print(f"{m['home']} {m['win'][0]}% | draw {m['win'][1]}% | {m['away']} {m['win'][2]}%  scorers:", ", ".join(f"{s['name']} {s['chance']:.0%}" for s in m["scorers"]))
