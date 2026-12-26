# Premier League Predictor

Predicts the final Premier League table by playing the rest of the season 20,000 times.

**[Open the demo](https://derricknguyen.vercel.app/demos/premier-league)** | [See the notebook](premier-league-forecast.ipynb) | [Run it in Colab](https://colab.research.google.com/github/nguyen-derrick/EPL-Prediction/blob/main/premier-league-forecast.ipynb)

By [Derrick Nguyen](https://derricknguyen.vercel.app/). Forecast made on December 25, 2026, using all 160 matches played up to December 21.

![Predicted final 2026-27 table with a likely points range for each team](docs/images/forecast-2026-27.png)

## 2026-27: who finishes where

Arsenal are clear favourites. They lead by 6 points and win the title in 76% of the simulated seasons.

| Team | Points now | Expected points | Likely range | Title | Top 4 | Go down |
| --- | --- | --- | --- | --- | --- | --- |
| Arsenal | 37 | 81 | 72 to 89 | 76% | >99% | <1% |
| Manchester City | 31 | 71 | 63 to 80 | 14% | 86% | <1% |
| Brighton | 30 | 67 | 59 to 76 | 5% | 71% | <1% |
| Liverpool | 29 | 65 | 57 to 74 | 3% | 58% | <1% |
| Leeds | 27 | 58 | 50 to 67 | <1% | 18% | <1% |
| Brentford | 25 | 57 | 49 to 66 | <1% | 15% | <1% |
| ... | | | | | | |
| Crystal Palace | 12 | 36 | 28 to 44 | <1% | <1% | 56% |
| Coventry | 16 | 35 | 27 to 43 | <1% | <1% | 63% |
| Ipswich | 12 | 29 | 22 to 37 | <1% | <1% | 89% |

The likely range is the middle 80% of the simulated seasons. See [all 20 teams](results/forecast_2026-27.csv).

One surprise: Manchester United are last with 11 points, but go down in only 16% of runs. The model also counts their earlier seasons and their shots on target, and both say they are better than their points.

![Chance of the title, the top 4 and relegation for every team](docs/images/chances-2026-27.png)

## 2027-28: an early look

This is much less certain. The three promoted teams are not known yet, and squads and managers will change. Ranges are close to 30 points wide.

| Team | Expected points | Likely range | Title | Top 4 |
| --- | --- | --- | --- | --- |
| Arsenal | 73 | 59 to 86 | 34% | 75% |
| Manchester City | 69 | 54 to 83 | 22% | 62% |
| Brighton | 64 | 49 to 78 | 10% | 44% |
| Liverpool | 62 | 47 to 77 | 9% | 40% |
| Bournemouth | 56 | 41 to 71 | 3% | 22% |
| Chelsea | 56 | 41 to 71 | 4% | 22% |
| Each promoted team | 37 | 21 to 53 | <1% | 1% |

Points are for seasons when the team is in the league. See [all teams](results/forecast_2027-28.csv).

![Early 2027-28 forecast with wide ranges](docs/images/forecast-2027-28.png)

## How it works

1. **Rate every team.** Each team gets an attack and a defence strength from past results, plus a home edge. A match from 240 days ago counts half as much as one today. Goals and shots on target count equally.
2. **Turn ratings into goals.** For each fixture, the two teams' strengths give the goals each side should score on average (a Poisson model).
3. **Play it out.** Start from the real table and play the 220 matches left, 20,000 times. Strengths move a little in each run, because they are only estimates.
4. **Count.** Expected points, ranges and chances all come from counting those runs.

For 2027-28, each run drops its own bottom three and keeps the other 17. Strengths move 7% closer to the average, which is what past seasons showed, and get extra random change. The three new teams copy the strength of promoted teams picked at random from the 45 since 2011-12.

The season forecast is in [predict.py](predict.py) and the charts are in [charts.py](charts.py). Single matches are in [matchday.py](matchday.py) and [market.py](market.py).

## How well it does

I went back to the same point in past seasons, after 160 matches, and let the model see only what was known then. All settings were chosen on seasons up to 2018-19. The results below are from 2019-20 onward.

![Model results against simple guesses](docs/images/test-results.png)

**Rest of the same season** (7 seasons)

| Method | Average miss in points | Champion | Top 4 | Relegated | Range held |
| --- | --- | --- | --- | --- | --- |
| Model | 5.6 | 7 of 7 | 3.3 of 4 | 2.1 of 3 | 75% |
| Model without shots on target | 5.7 | 7 of 7 | 3.1 of 4 | 2.3 of 3 | 77% |
| Points per game carried on | 7.0 | 4 of 7 | 3.4 of 4 | 2.3 of 3 | |
| Last season's points repeated | 11.1 | 3 of 7 | 2.6 of 4 | 1.3 of 3 | |

**The season after** (6 seasons)

| Method | Average miss in points | Champion | Top 4 | Relegated | Range held |
| --- | --- | --- | --- | --- | --- |
| Model | 9.9 | 4 of 6 | 2.7 of 4 | 1.5 of 3 | 79% |
| Points per game carried on | 13.3 | 2 of 6 | 2.1 of 4 | 1.2 of 3 | |
| Last season's points repeated | 11.3 | 3 of 6 | 2.5 of 4 | 1.1 of 3 | |

What this says:

- **It wins on points.** Its average miss is the lowest in both tests.
- **It loses on the top 4 and relegation in the same season.** Simply carrying on each team's points per game picked slightly more of both. In 2021-22 that simple guess also had the smaller miss.
- **Its ranges are a bit too narrow this season.** The 80% range held 75% of the time, and only 60% in 2024-25. For the season after it held 79%.
- **Do not expect 7 of 7 to last.** Seven seasons is a small sample, and Manchester City won four of them.
- **Shots on target help only a little.** They cut the miss by 0.1 points, and did not help pick the relegated teams.

Season by season results are in [test_by_season.csv](results/test_by_season.csv).

## One round at a time

`matchday.py` predicts single matches: who wins, the likeliest scores and who scores. The Boxing Day picks, with reasons, are at [Beat My Model](https://derricknguyen.vercel.app/demos/boxing-day).

```bash
python matchday.py 21       # one round, saved to results/round-21.json
python market.py --test     # every match since 2019-20, one by one
python market.py --tune     # how the settings were chosen, on 2012-13 to 2018-19
python matchday.py --test   # scorers in 2025-26
```

**What changed on December 26, 2026.** The first version learned from goals and shots only. Now it also learns from betting prices, because a price says how good the market thought each side was, whatever the score turned out to be. If a match has a price today, that counts for half of the prediction.

I went back through 2,303 matches from 2019-20 to 2025-26. Each was predicted using only what was known before it.

| Method | Right | Share | Log loss |
| --- | --- | --- | --- |
| Results only (the old way) | 1,223 | 53.1% | 0.982 |
| Results and past prices | 1,231 | 53.5% | 0.976 |
| Half that, half today's price | 1,243 | 54.0% | 0.972 |
| Betting market alone | 1,254 | 54.5% | 0.971 |
| Always the home team | 1,009 | 43.8% | |

Log loss marks the percentages, not just the pick. Lower is better.

- **It is better, but not by much.** That is 20 more right in 2,303.
- **It still does not beat the market.** Nothing here should be used to bet.
- **About 54% may be close to the limit.** Football has few goals and many draws, and even the market gets no further.
- **It never picked a draw,** although 23% of these matches were drawn. A draw is rarely the likeliest of the three results.
- **The scorer chances hold up.** Over 4,392 player matches in 2025-26, players given about 24% scored 24% of the time. Above 40% it said 48% and 50% scored, from only 30 cases.

[Round 17](results/round-17.json) was predicted by the first version. Rounds [18](results/round-18.json), [19](results/round-19.json) and [20](results/round-20.json) are the picks as posted on December 26, after that day's first five matches. They learned from past prices, but did not use the prices on the day. The season forecast above still uses results only.

Injured and suspended players are left out of the scorers, but their team is not marked down for missing them. Prices come from [football-data.co.uk](https://www.football-data.co.uk/) and, on the day, ESPN. Player stats come from [Fantasy Premier League](https://fantasy.premierleague.com/), and past ones from [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League). Player numbers change every day, so a later run will not match the saved file exactly.

## The original 2022-23 project

This started as a [notebook](premier-league-prediction-2022-2023-season.ipynb) that predicted the 2022-23 table from team stats such as expected goals and passing. It used results up to November 13, 2022.

Its headline was Arsenal winning the league. Manchester City won it, with 89 points to Arsenal's 84.

![Notebook predictions against real 2022-23 points](docs/images/notebook-2022-23.png)

| Method | Champion | Average miss in points | Top 4 | Relegated |
| --- | --- | --- | --- | --- |
| XGBoost | Arsenal | 8.35 | 3 of 4 | 1 of 3 |
| AdaBoost | Arsenal | 8.00 | 3 of 4 | 1 of 3 |
| Random Forest | Arsenal | 7.40 | 3 of 4 | 1 of 3 |
| Current model | Manchester City | 7.95 | 2 of 4 | 0 of 3 |
| Points per game carried on | Arsenal | 7.75 | 3 of 4 | 1 of 3 |

The first three rows are the notebook. The current model was run from the same day. It picks City with a 70% chance, but it is no better on points, and it does worse on the top 4 and relegation.

The lesson: the notebook gave one number per team and no chances. Arsenal's fast start looked certain when it was not. That is why every forecast here comes with a range and a chance.

## Limits

- It does not know about injuries, transfers, new managers, cup games or how hard a team is trying in May.
- It does not predict points deductions. One would change both forecasts. Tests count points won on the pitch, so the 2023-24 deductions for Everton and Nottingham Forest are left out.
- Promoted teams have no Premier League matches in the last season, so their ratings start from what past promoted teams did.
- Home edge is the same for every team.
- "Top 4" means league places 1 to 4, not who qualifies for Europe.

## The notebook

[premier-league-forecast.ipynb](premier-league-forecast.ipynb) walks through both seasons and the original 2022-23 analysis, with every table and graph and what I take from each one. It is saved with its results, so there is nothing to run.

## Run it

You need Python 3.11 or newer.

```bash
pip install -r requirements.txt
python predict.py --as-of 2026-12-21
```

This downloads the match data, makes both forecasts, runs the tests on past seasons and draws the charts. It takes about a minute. Leave out `--as-of` to use the newest results.

```bash
python -m pytest           # checks, including that this README matches the results
python predict.py --tune   # shows how the settings were chosen
```

Match data comes from [football-data.co.uk](https://www.football-data.co.uk/). It is downloaded to `data/` and not stored in this repo. The stats used in the 2022-23 notebook are explained in [docs/notebook-stats.md](docs/notebook-stats.md).
