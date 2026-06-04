"""Fuzzy matching for equipment names and user names using RapidFuzz."""

import os
from typing import Tuple, Optional
from rapidfuzz import process, fuzz

from src.utils import load_csv_config

# Paths relative to project root — resolved at import time
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_EQUIPMENT_CSV = os.path.join(_BASE_DIR, "config", "equipment_list.csv")
_USER_CSV = os.path.join(_BASE_DIR, "config", "user_list.csv")

# Thresholds
HIGH_SCORE = 85   # auto-correct above this score
LOW_SCORE = 50    # flag as Needs Review below this score


def _load_lists() -> Tuple[list[str], list[str]]:
    equipment = load_csv_config(_EQUIPMENT_CSV)
    users = load_csv_config(_USER_CSV)
    return equipment, users


def _match(value: str, candidates: list[str]) -> Tuple[Optional[str], float]:
    """
    Return (best_match, score).  Score is 0–100.
    Returns (None, 0) when the candidate list is empty or value is blank.
    """
    if not value or not candidates:
        return None, 0.0
    result = process.extractOne(value, candidates, scorer=fuzz.token_sort_ratio)
    if result is None:
        return None, 0.0
    best, score, _ = result
    return best, float(score)


def apply_fuzzy_matching(row: dict) -> dict:
    """
    In-place fuzzy matching on a single record dict.

    Adds:
        equipment_match_score  float
        user_match_score       float

    Modifies:
        equipment_name  — replaced with best match if score >= HIGH_SCORE
        user_name       — replaced with best match if score >= HIGH_SCORE
        review_status   — set to 'Needs Review' if any score < LOW_SCORE
    """
    equipment_list, user_list = _load_lists()

    # --- Equipment name ---
    eq_val = str(row.get("equipment_name", "")).strip()
    eq_match, eq_score = _match(eq_val, equipment_list)
    row["equipment_match_score"] = round(eq_score, 1)

    if eq_match and eq_score >= HIGH_SCORE:
        row["equipment_name"] = eq_match
    elif eq_score < LOW_SCORE and eq_val:
        row["review_status"] = "Needs Review"

    # --- User name ---
    user_val = str(row.get("user_name", "")).strip()
    user_match, user_score = _match(user_val, user_list)
    row["user_match_score"] = round(user_score, 1)

    if user_match and user_score >= HIGH_SCORE:
        row["user_name"] = user_match
    elif user_score < LOW_SCORE and user_val:
        row["review_status"] = "Needs Review"

    return row
