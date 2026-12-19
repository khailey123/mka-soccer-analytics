# MKA Boys Soccer Analytics (2026 Season)

Open-source release of the Montclair Kimberley Academy (MKA) Boys Soccer analytics platform, including pre-shot expected goals (xG), post-shot expected goals (PSxG), and full-season event data from the 2026 campaign (**11–6–2**, 19 games).

## Data Provenance

Every row in `data/soccer_games_2026.csv`, `data/soccer_shots_2026.csv`, and `data/soccer_events_2026.csv` includes a `data_source` column for full transparency:

- **`charted_live`**: 5,297 real film-charted match events (and 122 shots) logged on the MKA Analytics platform across 9 games (West Orange, Livingston, Columbia, St. Benedict's, Ridgewood, Glen Ridge, Irvington ECT, plus partial charting for Glen Ridge ECT and Newark Academy).
- **`simulated_from_charted`**: Score-matched shots and match events generated from the empirical distributions of the 9 live-charted games to complete the remaining 10 games (and partial games) from the official 19-game 2026 schedule.

All player references use anonymized jersey numbers only (no personal names).

## Included Files

- `soccer_xg_runner.py` — Direction-normalized pitch geometry, pre-shot xG and post-shot xG (PSxG) model training and cross-validation (Logistic Regression, Random Forest, XGBoost).
- `evaluate_soccer.py` — Command-line script to print the 2026 season summary and evaluate xG/PSxG models.
- `data/soccer_games_2026.csv` — 19-game 2026 schedule, results, scores, attacking directions, and data source counts.
- `data/soccer_shots_2026.csv` — 349 shots with pitch coordinates, shot context, goal-target grid, and `data_source`.
- `data/soccer_events_2026.csv` — 12893 match events (passes, tackles, clearances, dribbles, restarts, goalkeeping, shots).
- `requirements.txt` — Python dependencies.
- `LICENSE` — MIT License.

## Run

```bash
python -m pip install -r requirements.txt
python evaluate_soccer.py
```

To evaluate models strictly on the live-charted shots only:

```bash
python evaluate_soccer.py --only-charted
```
