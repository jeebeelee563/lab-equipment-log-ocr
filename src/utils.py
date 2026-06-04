"""Utility helpers shared across the pipeline."""

import pandas as pd
from datetime import datetime, timedelta
from typing import Optional


def calculate_duration(start_time: str, end_time: str) -> Optional[int]:
    """Return duration in minutes between HH:MM strings, or None if unparseable."""
    try:
        fmt = "%H:%M"
        start = datetime.strptime(start_time.strip(), fmt)
        end = datetime.strptime(end_time.strip(), fmt)
        delta = end - start
        if delta.total_seconds() < 0:
            # Overnight wrap — not expected for lab logs, return None
            return None
        return int(delta.total_seconds() // 60)
    except (ValueError, AttributeError):
        return None


def validate_required_fields(row: dict) -> list[str]:
    """Return a list of missing required field names."""
    required = ["date", "equipment_name", "user_name", "start_time", "end_time"]
    return [f for f in required if not str(row.get(f, "")).strip()]


def build_review_status(row: dict, confidence: float, threshold: float = 0.80) -> str:
    """
    Return 'Needs Review' when confidence is below threshold or required fields
    are missing, otherwise 'OK'.
    """
    if confidence < threshold:
        return "Needs Review"
    missing = validate_required_fields(row)
    if missing:
        return "Needs Review"
    return "OK"


def load_csv_config(path: str) -> list[str]:
    """
    Safely load a single-column CSV config file (UTF-8).
    Returns a list of string values, empty list on error.
    """
    try:
        df = pd.read_csv(path, encoding="utf-8")
        col = df.columns[0]
        return df[col].dropna().astype(str).str.strip().tolist()
    except Exception as e:
        print(f"[utils] Could not load config from {path}: {e}")
        return []
