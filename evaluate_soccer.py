#!/usr/bin/env python3
"""Evaluate MKA Boys Soccer 2026 season stats and xG / PSxG models from CSV data."""
import argparse
import json
from pathlib import Path

import pandas as pd
from soccer_xg_runner import train

DATA_DIR = Path(__file__).parent / "data"


def load_shots_payload(only_charted: bool = False):
    shots_df = pd.read_csv(DATA_DIR / "soccer_shots_2026.csv")
    if only_charted:
        shots_df = shots_df[shots_df["data_source"] == "charted_live"]
    payload = []
    for _, row in shots_df.iterrows():
        goal_target = None
        if pd.notna(row["goal_target_row"]) and pd.notna(row["goal_target_column"]):
            goal_target = {"row": int(row["goal_target_row"]), "column": int(row["goal_target_column"])}
        payload.append({
            "eventId": int(row["event_id"]),
            "gameId": int(row["game_group"]),
            "team": row["team"],
            "playerNumber": "" if pd.isna(row["player_number"]) else str(row["player_number"]),
            "eventType": row["event_type"],
            "startRow": float(row["start_row"]),
            "startColumn": float(row["start_column"]),
            "attackingGoalColumn": int(row["attacking_goal_column"]),
            "details": {
                "bodyPart": row["body_part"],
                "technique": row["technique"],
                "situation": row["situation"],
                "assistType": row["assist_type"],
                "defensivePressure": row["defensive_pressure"],
                "goalkeeperPosition": row["goalkeeper_position"],
                "shooterMovement": row["shooter_movement"],
                "firstTime": bool(row["first_time"]),
                "defendersInBox": row["defenders_in_box"],
                "dribbleBeforeShot": bool(row["dribble_before_shot"]),
                "touchesBeforeShot": row["touches_before_shot"],
                "goalTarget": goal_target,
            },
        })
    return payload


def main():
    parser = argparse.ArgumentParser(description="Run MKA Boys Soccer xG & season summary")
    parser.add_argument("--only-charted", action="store_true", help="Restrict model evaluation to live-charted shots only")
    args = parser.parse_args()

    games = pd.read_csv(DATA_DIR / "soccer_games_2026.csv")
    events = pd.read_csv(DATA_DIR / "soccer_events_2026.csv")
    shots_payload = load_shots_payload(only_charted=args.only_charted)

    w = int((games["result"] == "W").sum())
    l = int((games["result"] == "L").sum())
    t = int((games["result"] == "T").sum())
    print(f"MKA Boys Soccer 2026 — {len(games)} games ({w}-{l}-{t}), {len(events)} events, {len(shots_payload)} shots")
    print(f"Goals For: {int(games['mka_score'].sum())} | Goals Against: {int(games['opp_score'].sum())}")

    result = train({"shots": shots_payload})
    summary = {
        "training_shot_count": result.get("trainingShotCount"),
        "training_goal_count": result.get("trainingGoalCount"),
        "training_game_count": result.get("trainingGameCount"),
        "psxg_eligible_shot_count": result.get("psxgEligibleShotCount"),
        "validation": result.get("validation"),
    }
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
