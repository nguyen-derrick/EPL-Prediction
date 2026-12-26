"""Learn team strengths from betting prices as well as results, for single matches.

    python market.py --tune    show how the settings were chosen, on 2012-13 to 2018-19
    python market.py --test    predict every match from 2019-20 on, using only what was known before it

A price says how many goals the market expected from each side. That is a steadier guide to a team than
the score, which one deflection can change. Prices come from the football-data.co.uk files in data/.
"""

import argparse
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import predict

# Settings, chosen by `--tune` using matches up to May 2019 only.
PRICE_WEIGHT = 0.8  # how much a past match's price counts, next to its goals and shots
HALF_LIFE = 60  # a match this many days old counts half as much as one today
FIRST = 50  # start predicting a season after this many matches

GOALS = np.arange(11)
FACTORIAL = np.array([math.factorial(k) for k in GOALS], dtype=float)


def score_chances(home, away):
    """Chance of every score, for each pair of expected goals."""
    h, a = (np.exp(-x)[..., None] * x[..., None] ** GOALS / FACTORIAL for x in (np.asarray(home, float), np.asarray(away, float)))
    return h[..., :, None] * a[..., None, :]


def result_chances(scores):
    """Chance of a home win, a draw and an away win."""
    return np.stack([np.tril(scores, -1).sum((-2, -1)), np.trace(scores, axis1=-2, axis2=-1), np.triu(scores, 1).sum((-2, -1))], axis=-1)


# Every pair of expected goals worth trying, and what each would mean for the result and for over 2.5 goals.
STEPS = np.exp(np.linspace(np.log(0.2), np.log(4.5), 95))
TRY_HOME, TRY_AWAY = (grid.ravel() for grid in np.meshgrid(STEPS, STEPS, indexing="ij"))
TRY_SCORES = score_chances(TRY_HOME, TRY_AWAY)
TRY_RESULT = result_chances(TRY_SCORES)
TRY_OVER = TRY_SCORES[:, np.add.outer(GOALS, GOALS) > 2].sum(1)


def implied_goals(prices, over=None):
    """Expected goals for each side that best explain decimal prices for home, draw and away.

    `over` is the chance of more than 2.5 goals, if there is a price for it.
    """
    chances = 1 / np.asarray(prices, float)
    chances /= chances.sum()  # take out the bookmaker's margin
    miss = ((TRY_RESULT - chances) ** 2).sum(1)
    if over is not None and not np.isnan(over):
        miss = miss + 0.5 * (TRY_OVER - over) ** 2
    best = np.argsort(miss)[:4]
    weight = 1 / (miss[best] + 1e-7)
    return float(TRY_HOME[best] @ weight / weight.sum()), float(TRY_AWAY[best] @ weight / weight.sum())


def load_matches(as_of=None):
    """The matches from predict.py, with the goals each price expected and the market's own chances."""
    seasons = predict.load_matches(as_of)
    for code, games in seasons.items():
        raw = pd.read_csv(predict.DATA / f"{code}.csv", encoding="latin-1").dropna(subset=["HomeTeam", "FTHG"])
        name = "Avg" if "AvgH" in raw else "BbAv"
        prices = raw[[name + x for x in ("H", "D", "A")]].astype(float).to_numpy()
        over, under = (1 / raw[name + x].astype(float).to_numpy() for x in (">2.5", "<2.5"))
        rows = []
        for price, more in zip(prices, over / (over + under)):
            chances = 1 / price / (1 / price).sum()
            rows.append([*(implied_goals(price, more) if not np.isnan(price).any() else (np.nan, np.nan)), *chances])
        found = pd.DataFrame(rows, columns=["home_price", "away_price", "market_home", "market_draw", "market_away"])
        found["HomeTeam"], found["AwayTeam"] = raw.HomeTeam.to_numpy(), raw.AwayTeam.to_numpy()
        seasons[code] = games.merge(found, on=["HomeTeam", "AwayTeam"], how="left")
    return seasons


def strengths_at(seasons, code, played, price_weight=PRICE_WEIGHT, half_life=HALF_LIFE, typical=None):
    """Like predict.strengths_at, but learning mostly from prices. A match without one uses its goals and shots."""
    at = predict.SEASONS.index(code)
    games = pd.concat([*(seasons[c] for c in predict.SEASONS[max(0, at - predict.HISTORY) : at]), played], ignore_index=True)
    typical = predict.promoted_history(seasons, code).mean() if typical is None else typical
    start = {team: tuple(typical) for team in predict.promoted_teams(seasons, code)}
    results = predict.goals_and_shots(games, predict.SHOT_WEIGHT)
    prices = np.r_[games.home_price, games.away_price]
    learn = np.where(np.isnan(prices), results, (1 - price_weight) * results + price_weight * prices)
    base, edge, strengths = predict.fit_strengths(games, half_life, start=start, scored=learn)
    base, strengths = predict.centre(base, strengths, predict.teams_in(seasons[code]))
    return base, edge, strengths


def blend(ours, prices):
    """Half our model, half today's price."""
    return tuple(math.sqrt(a * b) for a, b in zip(ours, prices))


# ------------------------------------------------------------------ testing


def replay(job):
    """Go through a season day by day, predicting each match from what was known before it."""
    code, methods, step = job
    games, typical = SEASONS[code], predict.promoted_history(SEASONS, code).mean()
    days = [d for d in sorted(games.Date.unique()) if (games.Date < d).sum() >= FIRST]
    rows = []
    for i in range(0, len(days), step):
        before = games[games.Date < days[i]]
        for name, settings in methods.items():
            if settings is None:
                base, edge, s = predict.strengths_at(SEASONS, code, before)
            else:
                base, edge, s = strengths_at(SEASONS, code, before, *settings, typical=typical)
            for g in games[games.Date.isin(days[i : i + step])].itertuples():
                home = np.exp(base + edge + s.attack[g.HomeTeam] - s.defence[g.AwayTeam])
                away = np.exp(base + s.attack[g.AwayTeam] - s.defence[g.HomeTeam])
                real = 0 if g.FTHG > g.FTAG else 1 if g.FTHG == g.FTAG else 2
                rows.append((code, name, home, away, g.home_price, g.away_price, g.market_home, g.market_draw, g.market_away, real))
    return rows


def _share(seasons):
    global SEASONS
    SEASONS = seasons


def replay_all(seasons, codes, methods, step=1):
    with ProcessPoolExecutor(initializer=_share, initargs=(seasons,)) as pool:
        rows = [row for season in pool.map(replay, [(c, methods, step) for c in codes]) for row in season]
    columns = ["code", "name", "home", "away", "home_price", "away_price", "market_home", "market_draw", "market_away", "real"]
    return pd.DataFrame(rows, columns=columns).dropna().reset_index(drop=True)


def chances_of(home, away):
    """Result chances, allowing for expected goals being estimates."""
    noise = np.random.default_rng(predict.SEED).normal(0, predict.NOISE_NOW * math.sqrt(2), (60, 2))
    return np.mean([result_chances(score_chances(home * np.exp(a), away * np.exp(b))) for a, b in noise], axis=0)


def mark(chances, real):
    """Share of results picked, and the log loss (lower is better: it punishes being sure and wrong)."""
    return (chances.argmax(1) == real).mean(), -np.log(chances[np.arange(len(real)), real]).mean()


def tune(seasons):
    methods = {f"price weight {w}, half-life {h}": (w, h) for w in (0, 0.3, 0.6, 0.8, 0.9, 1) for h in (60, 90, 120, 240)}
    table = replay_all(seasons, predict.TUNE_SEASONS, methods, step=3)
    rows = []
    for name, t in table.groupby("name"):
        right, loss = mark(chances_of(t.home.to_numpy(), t.away.to_numpy()), t.real.to_numpy())
        rows.append((name, round(right, 3), round(loss, 4)))
    print(pd.DataFrame(rows, columns=["settings", "right", "log loss"]).sort_values("log loss").to_string(index=False))


def test(seasons):
    table = replay_all(seasons, predict.TEST_SEASONS, {"old": None, "new": (PRICE_WEIGHT, HALF_LIFE)})
    old, new = (table[table.name == n].reset_index(drop=True) for n in ("old", "new"))
    real, rows = new.real.to_numpy(), []
    half = np.sqrt(new[["home", "away"]].to_numpy() * new[["home_price", "away_price"]].to_numpy())
    for name, chances in {
        "Results only (the old way)": chances_of(old.home.to_numpy(), old.away.to_numpy()),
        "Results and past prices": chances_of(new.home.to_numpy(), new.away.to_numpy()),
        "Half that, half today's price": chances_of(half[:, 0], half[:, 1]),
        "Betting market alone": new[["market_home", "market_draw", "market_away"]].to_numpy(),
        "Always the home team": np.tile([0.98, 0.01, 0.01], (len(real), 1)),
    }.items():
        right, loss = mark(chances, real)
        draws = (chances.argmax(1) == 1).sum()
        rows.append({"method": name, "matches": len(real), "right": int(round(right * len(real))), "draws_picked": int(draws), "share": round(right, 6),
                     "log_loss": round(loss, 4) if "Always" not in name else np.nan})
    out = pd.DataFrame(rows)
    out.to_csv(predict.RESULTS / "single_matches.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune or test single-match predictions that learn from prices.")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--test", action="store_true")
    options = parser.parse_args()
    found = load_matches()
    if options.tune:
        tune(found)
    if options.test or not options.tune:
        test(found)
