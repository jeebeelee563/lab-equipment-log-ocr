"""Utility helpers shared across the pipeline."""

import pandas as pd
from datetime import datetime, timedelta
from typing import Optional

# ---------------------------------------------------------------------------
# Korean column label mapping  (internal key → display label)
# ---------------------------------------------------------------------------

COLUMN_LABELS_KO: dict[str, str] = {
    "date":                 "날짜",
    "equipment_name":       "장비명",
    "user_name":            "사용자",
    "affiliation":          "소속",
    "start_time":           "시작시간",
    "end_time":             "종료시간",
    "duration":             "사용시간(분)",
    "purpose":              "사용목적",
    "notes":                "비고",
    "confidence":           "OCR신뢰도",
    "review_status":        "검토상태",
    "equipment_match_score":"장비매칭점수",
    "user_match_score":     "사용자매칭점수",
}

# Reverse map for restoring internal keys after user edits Korean-named columns
COLUMN_LABELS_KO_INV: dict[str, str] = {v: k for k, v in COLUMN_LABELS_KO.items()}


# Characters treated as "same as the row above" (ditto marks)
_DITTO_VALUES = {'"', '〃', "''", '"', '동상', '상동', '위와같음', '위와 같음'}

# Columns excluded from ditto resolution (numeric/computed)
_DITTO_SKIP_COLS = {"confidence", "duration", "equipment_match_score", "user_match_score"}


def calculate_duration(start_time: str, end_time: str) -> Optional[int]:
    """
    Return duration in minutes between HH:MM strings.

    Handles the common handwritten case where end time is written in
    12-hour format without AM/PM (e.g. start=12:40, end=1:30 → 13:30).
    Overnight equipment (incubators, sterilizers, dryers) produces a
    negative delta which is returned as-is after adding 24 h.
    """
    try:
        fmt = "%H:%M"
        start = datetime.strptime(start_time.strip(), fmt)
        end   = datetime.strptime(end_time.strip(), fmt)
        delta = end - start

        # end < start: could be 12-hour PM notation or genuine overnight.
        # Heuristic: if start is before 17:00 and end hour < 12,
        # treat end as PM (e.g. "1:30" → 13:30).
        # If start is 17:00 or later, assume overnight equipment
        # (incubator, sterilizer, dryer running through the night).
        if delta.total_seconds() < 0:
            if end.hour < 12 and start.hour < 17:
                end_pm = end + timedelta(hours=12)
                delta_pm = end_pm - start
                if delta_pm.total_seconds() > 0:
                    return int(delta_pm.total_seconds() // 60)
            # Overnight
            overnight = delta + timedelta(hours=24)
            return int(overnight.total_seconds() // 60)

        return int(delta.total_seconds() // 60)
    except (ValueError, AttributeError):
        return None


def parse_duration_string(raw: str) -> Optional[int]:
    """
    Parse a duration written directly in the 사용시간 column.
    Supports:
      "1:30"  → 90 min  (H:MM  = hours:minutes)
      "90"    → 90 min  (bare minutes)
      "1h30"  → 90 min
      "1시간30분" → 90 min
    Returns None if unrecognisable.
    """
    import re
    raw = raw.strip()
    # H:MM or HH:MM treated as hours:minutes (not a clock time)
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", raw)
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    # Bare integer → minutes
    m = re.fullmatch(r"(\d+)", raw)
    if m:
        return int(m.group(1))
    # "1h30" / "1H30"
    m = re.fullmatch(r"(\d+)[hH](\d*)", raw)
    if m:
        return int(m.group(1)) * 60 + (int(m.group(2)) if m.group(2) else 0)
    # "1시간 30분" / "1시간"
    m = re.search(r"(\d+)시간(?:\s*(\d+)분)?", raw)
    if m:
        return int(m.group(1)) * 60 + (int(m.group(2)) if m.group(2) else 0)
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


def resolve_ditto_marks(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace ditto-mark cells with the value from the row above.

    Ditto marks recognised: " 〃 '' 동상 상동 위와같음 위와 같음
    When start_time or end_time is filled this way, duration is recalculated.

    Operates row-by-row from top to bottom so chains (row 3 copies row 2
    which copied row 1) resolve correctly.
    """
    if df.empty:
        return df

    df = df.copy()
    target_cols = [c for c in df.columns if c not in _DITTO_SKIP_COLS]

    for i in range(1, len(df)):
        time_updated = False
        for col in target_cols:
            cell = str(df.at[i, col]).strip()
            if cell in _DITTO_VALUES:
                df.at[i, col] = df.at[i - 1, col]
                if col in ("start_time", "end_time"):
                    time_updated = True

        # Recalculate duration when time fields were filled from above
        if time_updated:
            dur = calculate_duration(
                str(df.at[i, "start_time"]),
                str(df.at[i, "end_time"]),
            )
            if dur is not None:
                df.at[i, "duration"] = dur

    return df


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
