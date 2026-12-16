
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "synthetic_scores.csv"
MODEL_DIR = BASE_DIR / "models"


# --------------------------------------------------
# DATASET CONFIGURATION
# --------------------------------------------------

ROUND_COLUMNS = [
    "round1",
    "round2",
    "round3",
    "round4",
    "round5"
]

# -50 means the student did not attempt that round.
PENALTY_SCORE = -50

# Input features available before Round 3.
FEATURES = [
    "round1",
    "round2",
    "round1_attempted",
    "round2_attempted"
]

# Regression targets.
TARGETS = [
    "round3",
    "round4",
    "round5"
]

# Classification labels.
CLASS_LABELS = {
    "Low": 0,
    "Average": 1,
    "High": 2
}


# --------------------------------------------------
# DATA VALIDATION
# --------------------------------------------------

def validate_data(df):
    required_columns = (
        ["student_id"] + ROUND_COLUMNS +
        ["final_avg", "category"]
    )

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df[required_columns].isnull().any().any():
        raise ValueError(
            "Dataset contains missing values."
        )

    if df["student_id"].duplicated().any():
        raise ValueError(
            "Duplicate student IDs found."
        )

    valid_scores = [-50] + list(range(0, 101, 5))
    for col in ROUND_COLUMNS:
        if not df[col].isin(valid_scores).all():
            raise ValueError(
                f"Invalid score found in {col}. "
                "Scores must be 0-100 or -50."
            )

    return True


# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

def add_attempt_features(df):
    df = df.copy()

    for col in ["round1", "round2"]:
        df[f"{col}_attempted"] = (
            df[col] != PENALTY_SCORE
        ).astype(int)

    return df


# --------------------------------------------------
# FINAL AVERAGE AND CATEGORY
# --------------------------------------------------

def calculate_final_average(df):
    return df[ROUND_COLUMNS].mean(axis=1)


def assign_category(avg):
    if avg >= 80:
        return "High"
    elif avg >= 60:
        return "Average"
    else:
        return "Low"


# --------------------------------------------------
# LOAD AND PREPARE DATA
# --------------------------------------------------

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    validate_data(df)

    calculated_avg = calculate_final_average(df)

    if not np.allclose(
        calculated_avg,
        df["final_avg"],
        atol=0.01
    ):
        raise ValueError(
            "Some final_avg values do not match "
            "the average of the five rounds."
        )

    calculated_categories = calculated_avg.apply(
        assign_category
    )

    if not (
        calculated_categories == df["category"]
    ).all():
        raise ValueError(
            "Some categories do not match "
            "the final average."
        )

    df = add_attempt_features(df)

    return df
