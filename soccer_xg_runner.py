#!/usr/bin/env python3
"""Train and score the tracker-compatible pre-shot xG and post-shot xG models.

The runner accepts JSON through stdin and keeps the Python/ML boundary server-side.
It follows the supplied fixed package's key rules: direction-normalized pitch
geometry, tracker goal-map row flip, pre-shot xG for all shots, and PSxG only for
Goal/Save shots that include a valid target.
"""
import base64
import io
import json
import sys
import warnings

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

CAT_COLUMNS = [
    "body_part", "technique", "situation", "assist_type", "defensive_pressure",
    "goalkeeper_position", "shooter_movement",
]
NUM_COLUMNS = [
    "distance_to_goal", "angle_to_goal", "first_time", "defenders_in_box",
    "dribble_before_shot", "touches_before_shot",
]
POST_COLUMNS = NUM_COLUMNS + ["target_height", "target_column"]
SHOT_RESULTS = {"Goal", "Save", "Blocked", "Wide", "Over", "Post"}


def number(value, fallback=0.0):
    if value == "4+":
        return 4.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def as_bool(value):
    return 1.0 if value is True or value == 1 or value == "1" else 0.0


def prepare_rows(shots):
    rows = []
    for shot in shots:
        if shot.get("eventType") not in SHOT_RESULTS:
            continue
        details = shot.get("details") or {}
        goal_column = shot.get("attackingGoalColumn")
        if goal_column not in (0, 41):
            continue
        start_column = number(shot.get("startColumn"))
        start_row = number(shot.get("startRow"))
        distance = abs(goal_column - start_column)
        lateral = abs(start_row - 13.0)
        # Goal-facing geometry after normalizing each team/half toward its goal.
        angle = float(np.arctan2(lateral, max(distance, 0.5)))
        target = details.get("goalTarget")
        target_row = target.get("row") if isinstance(target, dict) else None
        target_column = target.get("column") if isinstance(target, dict) else None
        target_valid = isinstance(target_row, int) and 0 <= target_row <= 2 and isinstance(target_column, int) and 0 <= target_column <= 7
        rows.append({
            "event_id": shot.get("eventId"),
            "game_id": shot.get("gameId"),
            "team": shot.get("team"),
            "player_number": shot.get("playerNumber"),
            "event_type": shot.get("eventType"),
            "is_goal": 1 if shot.get("eventType") == "Goal" else 0,
            "attacking_goal_column": goal_column,
            "body_part": details.get("bodyPart") or "Other",
            "technique": details.get("technique") or "Driven",
            "situation": details.get("situation") or "Open play",
            "assist_type": details.get("assistType") or "None",
            "defensive_pressure": details.get("defensivePressure") or "None",
            "goalkeeper_position": details.get("goalkeeperPosition") or "Not visible",
            "shooter_movement": details.get("shooterMovement") or "Stationary",
            "distance_to_goal": distance,
            "angle_to_goal": angle,
            "first_time": as_bool(details.get("firstTime")),
            "defenders_in_box": number(details.get("defendersInBox")),
            "dribble_before_shot": as_bool(details.get("dribbleBeforeShot")),
            "touches_before_shot": number(details.get("touchesBeforeShot"), 1.0),
            # Tracker map uses 0 at visual top; flip to physical target height.
            "target_height": 2 - target_row if target_valid else np.nan,
            "target_column": target_column if target_valid else np.nan,
            "has_valid_target": target_valid,
        })
    return pd.DataFrame(rows)


def make_pipeline(features, model_kind):
    categorical = [c for c in features if c in CAT_COLUMNS]
    numeric = [c for c in features if c not in categorical]
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", "passthrough", numeric),
    ])
    if model_kind == "logistic":
        model = LogisticRegression(max_iter=2000, C=1.0, random_state=42)
    else:
        model = RandomForestClassifier(
            n_estimators=350, min_samples_leaf=3, class_weight="balanced",
            random_state=42, n_jobs=-1,
        )
    return Pipeline([("features", preprocessor), ("model", model)])


def safe_metrics(actuals, probabilities):
    if len(actuals) < 2 or len(set(actuals)) < 2:
        return {}
    try:
        return {
            "logLoss": round(float(log_loss(actuals, probabilities)), 4),
            "brierScore": round(float(brier_score_loss(actuals, probabilities)), 4),
            "rocAuc": round(float(roc_auc_score(actuals, probabilities)), 4),
        }
    except ValueError:
        return {}


def choose_model(df, features):
    candidates = {}
    groups = df["game_id"].astype(str).values
    groups_count = len(set(groups))
    if groups_count >= 2 and len(df) >= 12:
        folds = min(5, groups_count)
        splitter = GroupKFold(n_splits=folds)
        for kind in ("logistic", "random_forest"):
            actuals, probabilities = [], []
            for train_index, test_index in splitter.split(df[features], df["is_goal"], groups):
                y_train = df.iloc[train_index]["is_goal"]
                if len(set(y_train)) < 2:
                    continue
                pipeline = make_pipeline(features, kind)
                pipeline.fit(df.iloc[train_index][features], y_train)
                probabilities.extend(pipeline.predict_proba(df.iloc[test_index][features])[:, 1].tolist())
                actuals.extend(df.iloc[test_index]["is_goal"].tolist())
            metrics = safe_metrics(actuals, probabilities)
            if metrics:
                candidates[kind] = metrics
    selected = min(candidates, key=lambda kind: candidates[kind]["logLoss"]) if candidates else "random_forest"
    pipeline = make_pipeline(features, selected)
    pipeline.fit(df[features], df["is_goal"])
    return pipeline, selected, candidates


def score_rows(df, xg_model, psxg_model):
    if len(df) == 0:
        return []
    xg = xg_model.predict_proba(df[CAT_COLUMNS + NUM_COLUMNS])[:, 1]
    psxg = [None] * len(df)
    eligible = (df["event_type"].isin(["Goal", "Save"])) & df["has_valid_target"] & (psxg_model is not None)
    if eligible.any():
        values = psxg_model.predict_proba(df.loc[eligible, CAT_COLUMNS + POST_COLUMNS])[:, 1]
        for index, value in zip(df.index[eligible], values):
            psxg[df.index.get_loc(index)] = float(value)
    output = []
    for row, xg_value, psxg_value in zip(df.to_dict("records"), xg, psxg):
        goal = row["is_goal"]
        output.append({
            "eventId": int(row["event_id"]),
            "attackingGoalColumn": int(row["attacking_goal_column"]),
            "xg": round(float(xg_value), 5),
            "psxg": round(float(psxg_value), 5) if psxg_value is not None else None,
            "psxgMinusXg": round(float(psxg_value - xg_value), 5) if psxg_value is not None else None,
            "goalMinusXg": round(float(goal - xg_value), 5),
            "goalMinusPsxg": round(float(goal - psxg_value), 5) if psxg_value is not None else None,
        })
    return output


def train(payload):
    df = prepare_rows(payload.get("shots", []))
    if len(df) < 10:
        raise ValueError("At least 10 direction-configured soccer shots are needed before training.")
    if len(set(df["is_goal"])) < 2:
        raise ValueError("Training needs both a goal and a non-goal shot.")
    xg_model, xg_kind, xg_candidates = choose_model(df, CAT_COLUMNS + NUM_COLUMNS)
    psxg_df = df[(df["event_type"].isin(["Goal", "Save"])) & df["has_valid_target"]].copy()
    psxg_model = None
    psxg_kind = None
    psxg_candidates = {}
    if len(psxg_df) >= 10 and len(set(psxg_df["is_goal"])) == 2:
        psxg_model, psxg_kind, psxg_candidates = choose_model(psxg_df, CAT_COLUMNS + POST_COLUMNS)
    artifact = {
        "version": "soccer-xg-fixed-v2",
        "xgModel": xg_model,
        "psxgModel": psxg_model,
    }
    stream = io.BytesIO()
    joblib.dump(artifact, stream)
    validation = {
        "xg": {"selectedModel": xg_kind, "candidates": xg_candidates},
        "psxg": {
            "available": psxg_model is not None,
            "selectedModel": psxg_kind,
            "candidates": psxg_candidates,
            "eligibleShots": int(len(psxg_df)),
        },
        "experimental": len(df) < 100,
    }
    return {
        "artifactBase64": base64.b64encode(stream.getvalue()).decode("ascii"),
        "trainingShotCount": int(len(df)),
        "trainingGoalCount": int(df["is_goal"].sum()),
        "trainingGameCount": int(df["game_id"].nunique()),
        "psxgEligibleShotCount": int(len(psxg_df)),
        "validation": validation,
        "scores": score_rows(df, xg_model, psxg_model),
    }


def score(payload):
    raw = base64.b64decode(payload["artifactBase64"])
    artifact = joblib.load(io.BytesIO(raw))
    df = prepare_rows(payload.get("shots", []))
    return {"scores": score_rows(df, artifact["xgModel"], artifact.get("psxgModel"))}


def main():
    payload = json.loads(sys.stdin.read())
    result = train(payload) if payload.get("action") == "train" else score(payload)
    print(json.dumps(result))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"error": str(error)}))
        sys.exit(1)