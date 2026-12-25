# Stats used in the 2022-23 notebook

The [original notebook](../premier-league-prediction-2022-2023-season.ipynb) used these team stats from FBref, averaged per match. The current model in [predict.py](../predict.py) uses only goals and shots on target.

## Main Stats

- xG: Expected goals.
- xGA: Expected allowed goals.
- Poss: Ball possession.
- GF: Goals scored.
- GA: Goals allowed.

## Shooting Stats

- Sh: Total number of shots.
- SoT: Shots on target.
- Dist: Average distance (in yards) from goal of all shots taken.
- FK: Shots from free kicks.
- PK: Penalty kicks made.
- PKatt: Penalty kicks attempted.

## Passing Stats

- KP: Passes that directly lead to a shot.
- 1/3: Completed passes that enter the final third of the pitch during offense.
- PPA: Completed passes into the 18-yard box, excluding set pieces.
- CrsPA: Completed crosses into the 18-yard box.
- Prog: Progressive passes, completed passes that advance the ball towards the opponent's goal by at least 10 yards from its furthest point in the last six passes, or any completed pass into the penalty area.

## Possession Stats

- Att 3rd: Touches in the attacking third of the pitch.
- Att Pen: Touches in the attacking penalty area.
- Prog: Progressive passes received, completed passes that advance the ball towards the opponent's goal by at least 10 yards from its furthest point in the last six passes, or any completed pass into the penalty area.

## Goal and Shot Creation Stats

- SCA: Shot-creating actions, the two offensive actions directly leading to a shot, such as passes, dribbles, and drawing fouls.

## Pass Type Stats

- TB: Completed pass sent between back defenders into open space.
