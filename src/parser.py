"""
Parse raw OCR text into structured lab-log records.

Architecture:
  1. Group OCR result boxes by Y-coordinate → physical rows in the image
  2. Detect and skip header rows
  3. If a header row was found, use X-positions to assign cells to columns
  4. Otherwise fall back to regex-based field extraction per row
  5. Any unparseable field is left blank and the row is flagged for review

Korean is the default context; English names, company suffixes, abbreviations,
and mixed Korean-English strings are preserved as-is throughout.
"""

import re
from typing import Optional

from src.utils import calculate_duration, build_review_status, parse_duration_string


# ---------------------------------------------------------------------------
# Y-coordinate row grouping
# ---------------------------------------------------------------------------

def _center_y(ocr_item: dict) -> float:
    """Return the vertical centre of an OCR bounding box."""
    bbox = ocr_item.get("bbox", [])
    if bbox:
        ys = [pt[1] for pt in bbox]
        return (min(ys) + max(ys)) / 2.0
    return 0.0


def _left_x(ocr_item: dict) -> float:
    """Return the left edge X of an OCR bounding box."""
    bbox = ocr_item.get("bbox", [])
    if bbox:
        return min(pt[0] for pt in bbox)
    return 0.0


def _bbox_height(ocr_item: dict) -> float:
    bbox = ocr_item.get("bbox", [])
    if bbox:
        ys = [pt[1] for pt in bbox]
        return max(ys) - min(ys)
    return 20.0


def group_ocr_by_row(ocr_results: list[dict]) -> list[list[dict]]:
    """
    Sort OCR items top-to-bottom, then group items whose vertical centres
    fall within the same band (tolerance = half the median box height).

    Returns a list of rows; each row is a list of OCR items sorted left-to-right.
    """
    if not ocr_results:
        return []

    # Estimate a sensible row-merge tolerance from box heights
    heights = [_bbox_height(r) for r in ocr_results if _bbox_height(r) > 0]
    tolerance = (sorted(heights)[len(heights) // 2] * 0.6) if heights else 15.0

    sorted_items = sorted(ocr_results, key=_center_y)

    rows: list[list[dict]] = []
    current_row: list[dict] = [sorted_items[0]]
    current_band_y = _center_y(sorted_items[0])

    for item in sorted_items[1:]:
        cy = _center_y(item)
        if abs(cy - current_band_y) <= tolerance:
            current_row.append(item)
            # Update band centre to the running average so long rows stay together
            current_band_y = sum(_center_y(i) for i in current_row) / len(current_row)
        else:
            rows.append(sorted(current_row, key=_left_x))
            current_row = [item]
            current_band_y = cy

    rows.append(sorted(current_row, key=_left_x))
    return rows


# ---------------------------------------------------------------------------
# Header row detection — two tiers
# ---------------------------------------------------------------------------

# Tier-1: any header-like row (equipment info, title, column labels, …)
_HEADER_KEYWORDS = {
    "날짜", "일자", "일시", "장비", "기기", "기계", "장비명", "기기명",
    "사용자", "성명", "이름", "사용자명", "소속", "기관", "소속기관",
    "시작", "종료", "시간", "사용시간", "시작시간", "종료시간",
    "목적", "사용목적", "용도", "비고", "메모", "확인",
    "date", "equipment", "user", "name", "affiliation", "organization",
    "start", "end", "time", "duration", "purpose", "notes", "remark",
}

# Tier-2: the specific data-entry header that marks column labels for user records.
# Must have at least one USER token AND one TIME token to qualify.
_DATA_HEADER_USER = {
    "사용자", "성명", "이름", "사용자명", "user", "name",
}
_DATA_HEADER_TIME = {
    "시작", "종료", "시간", "시작시간", "종료시간", "사용시간",
    "start", "end", "time", "duration",
}


def _is_header_row(row_items: list[dict]) -> bool:
    """Return True when a majority of tokens match known header keywords."""
    tokens = [r.get("text", "").strip().lower() for r in row_items]
    hits = sum(1 for t in tokens if t in _HEADER_KEYWORDS)
    return hits >= max(1, len(tokens) // 3)


def _is_data_entry_header(row_items: list[dict]) -> bool:
    """
    Return True only for the row that labels the user-data columns.
    Requires both a user-name token and a time token to be present.
    This lets us skip equipment-info rows like "장비명: 공초점현미경".
    """
    tokens = {r.get("text", "").strip().lower() for r in row_items}
    # Also check substrings for compound tokens (e.g. "시작시간" contains "시작")
    def _any_match(keyword_set: set) -> bool:
        return any(
            kw == tok or kw in tok
            for tok in tokens
            for kw in keyword_set
        )
    return _any_match(_DATA_HEADER_USER) and _any_match(_DATA_HEADER_TIME)


# ---------------------------------------------------------------------------
# Column mapping via header X-positions
# ---------------------------------------------------------------------------

# Maps header text → canonical field name
# Includes common OCR misread variants (e.g. '시자' for '시작', '시간' alone)
_HEADER_TO_FIELD = {
    "날짜": "date", "일자": "date", "일시": "date", "date": "date",
    "장비": "equipment_name", "기기": "equipment_name", "장비명": "equipment_name",
    "기기명": "equipment_name", "equipment": "equipment_name",
    "사용자": "user_name", "성명": "user_name", "이름": "user_name",
    "사용자명": "user_name", "user": "user_name", "name": "user_name",
    "소속": "affiliation", "기관": "affiliation", "소속기관": "affiliation",
    "affiliation": "affiliation", "organization": "affiliation",
    "시작": "start_time", "시작시간": "start_time", "start": "start_time",
    "시자": "start_time",   # OCR misread of '시작'
    "시간": "start_time",   # bare '시간' defaults to start (will be corrected below)
    "종료": "end_time", "종료시간": "end_time", "end": "end_time",
    "종료시": "end_time",   # truncated OCR variant
    "사용시간": "duration", "duration": "duration",
    "목적": "purpose", "사용목적": "purpose", "용도": "purpose", "purpose": "purpose",
    "비고": "notes", "메모": "notes", "notes": "notes", "remark": "notes",
}


def _build_column_map(header_items: list[dict]) -> list[tuple[float, float, str]]:
    """
    Return a list of (x_start, x_end, field_name) tuples derived from header items.
    Used to assign data cells to fields by X-overlap.
    """
    columns = []
    for i, item in enumerate(header_items):
        label = item.get("text", "").strip().lower()
        field = _HEADER_TO_FIELD.get(label)
        if not field:
            continue
        bbox = item.get("bbox", [])
        if not bbox:
            continue
        xs = [pt[0] for pt in bbox]
        x_start = min(xs)
        # x_end = midpoint to next header (or +200 for last column)
        if i + 1 < len(header_items):
            next_xs = [pt[0] for pt in (header_items[i + 1].get("bbox") or [])]
            x_end = min(next_xs) if next_xs else x_start + 200
        else:
            x_end = x_start + 300
        columns.append((x_start, x_end, field))
    return columns


def _assign_by_column(data_items: list[dict],
                      column_map: list[tuple[float, float, str]]) -> dict:
    """
    Assign each OCR item to its column by X-overlap, building a partial record.
    Items that don't match any column go into 'notes'.
    """
    buckets: dict[str, list[str]] = {}
    unmatched: list[str] = []

    for item in data_items:
        bbox = item.get("bbox", [])
        text = item.get("text", "").strip()
        if not text:
            continue
        if bbox:
            item_cx = sum(pt[0] for pt in bbox) / len(bbox)
        else:
            item_cx = 0.0

        assigned = False
        for x_start, x_end, field in column_map:
            if x_start <= item_cx <= x_end:
                buckets.setdefault(field, []).append(text)
                assigned = True
                break
        if not assigned:
            unmatched.append(text)

    record: dict = {f: " ".join(v) for f, v in buckets.items()}
    if unmatched:
        record.setdefault("notes", " ".join(unmatched))
    return record


# ---------------------------------------------------------------------------
# Date patterns
# ---------------------------------------------------------------------------

_DATE_PATTERNS = [
    r"(\d{4})[-./](\d{1,2})[-./](\d{1,2})",   # 2024-01-15
    r"(\d{2})[-./](\d{1,2})[-./](\d{1,2})",    # 24-01-15
    r"(\d{4})년\s*(\d{1,2})월\s*(\d{1,2})일",  # 2024년 1월 15일
    r"(\d{1,2})월\s*(\d{1,2})일",              # 1월 15일  (no year)
]


def _parse_date(text: str) -> Optional[str]:
    # Full date
    for pat in _DATE_PATTERNS[:3]:
        m = re.search(pat, text)
        if m:
            g = m.groups()
            try:
                if len(g[0]) == 4:
                    return f"{g[0]}-{int(g[1]):02d}-{int(g[2]):02d}"
                else:
                    return f"{2000 + int(g[0])}-{int(g[1]):02d}-{int(g[2]):02d}"
            except ValueError:
                pass
    # Month + day only
    m = re.search(_DATE_PATTERNS[3], text)
    if m:
        try:
            return f"--{int(m.group(1)):02d}-{int(m.group(2)):02d}"
        except ValueError:
            pass
    return None


# ---------------------------------------------------------------------------
# Time range patterns
# ---------------------------------------------------------------------------

_TIME_RANGE_PATTERNS = [
    # HH:MM - HH:MM  (colon separator)
    r"(\d{1,2}:\d{2})\s*[-~–]\s*(\d{1,2}:\d{2})",
    # HH.MM - HH.MM  (period — OCR often reads ':' as '.')
    r"(\d{1,2}\.\d{2})\s*[-~–]\s*(\d{1,2}\.\d{2})",
    # Korean: 14시 - 15시
    r"(\d{1,2}시(?:\s*\d{1,2}분)?)\s*[-~–]\s*(\d{1,2}시(?:\s*\d{1,2}분)?)",
    # Two adjacent bare tokens with no separator (separate table cells joined)
    r"(\d{1,2}[:.]\d{2})\s+(\d{1,2}[:.]\d{2})",
]


def _normalise_time_token(token: str) -> Optional[str]:
    """Convert various time token formats → HH:MM."""
    token = token.strip()
    # HH:MM
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", token)
    if m:
        return f"{int(m.group(1)):02d}:{m.group(2)}"
    # HH.MM  — OCR frequently substitutes '.' for ':'
    m = re.fullmatch(r"(\d{1,2})\.(\d{2})", token)
    if m:
        h, mm = int(m.group(1)), int(m.group(2))
        if 0 <= h <= 23 and 0 <= mm <= 59:
            return f"{h:02d}:{mm:02d}"
    # Korean 14시 / 14시30분
    m = re.fullmatch(r"(\d{1,2})시\s*(\d{1,2})?분?", token)
    if m:
        h = int(m.group(1))
        mm = int(m.group(2)) if m.group(2) else 0
        return f"{h:02d}:{mm:02d}"
    # Bare 4-digit block: 1400 → 14:00
    m = re.fullmatch(r"(\d{2})(\d{2})", token)
    if m:
        h, mm = int(m.group(1)), int(m.group(2))
        if 0 <= h <= 23 and 0 <= mm <= 59:
            return f"{h:02d}:{mm:02d}"
    return None


def _parse_time_range(text: str):
    for pat in _TIME_RANGE_PATTERNS:
        m = re.search(pat, text)
        if m:
            s = _normalise_time_token(m.group(1))
            e = _normalise_time_token(m.group(2))
            if s and e:
                return s, e
    return None, None


# ---------------------------------------------------------------------------
# Affiliation patterns
# ---------------------------------------------------------------------------

_AFFILIATION_PATTERNS = [
    r"\(주\)[가-힣A-Za-z0-9\s]+",
    r"주식회사\s*[가-힣A-Za-z0-9\s]+",
    r"[가-힣A-Za-z0-9\s]+\(주\)",
    r"[A-Za-z][A-Za-z0-9\s]*\bInc\.",
    r"[A-Za-z][A-Za-z0-9\s]*\bCo\.,?\s*Ltd\.",
    r"[A-Za-z][A-Za-z0-9\s]*\bLtd\.",
    r"[A-Za-z][A-Za-z0-9\s]*\bLLC\b",
    r"[가-힣]+(?:대학교|연구소|연구원|기업|회사)",
    # Department/lab abbreviation with responsible person: ENT(김한수), BIO(홍길동)
    r"[A-Za-z가-힣0-9\-]+\([가-힣A-Za-z0-9\s]+\)",
]


def _parse_affiliation(text: str) -> Optional[str]:
    for pat in _AFFILIATION_PATTERNS:
        m = re.search(pat, text)
        if m:
            return m.group(0).strip()
    return None


# ---------------------------------------------------------------------------
# Equipment keywords
# ---------------------------------------------------------------------------

_EQUIPMENT_KEYWORDS = [
    "confocal", "HPLC", "LC-MS", "GC-MS", "qPCR", "PCR",
    "microscope", "현미경", "공초점현미경",
    "centrifuge", "원심분리기",
    "incubator", "배양기",
    "SEM", "TEM", "AFM", "NMR", "FTIR",
    "flow cytometer", "유세포분석기",
    "spectrophotometer", "분광광도계",
]

_EQUIPMENT_RE = re.compile(
    "|".join(re.escape(k) for k in _EQUIPMENT_KEYWORDS),
    re.IGNORECASE,
)


def _parse_equipment(text: str) -> Optional[str]:
    m = _EQUIPMENT_RE.search(text)
    return m.group(0).strip() if m else None


# ---------------------------------------------------------------------------
# User name heuristic
# ---------------------------------------------------------------------------

_KO_NAME_RE = re.compile(r"[가-힣]{2,4}")
_EN_NAME_RE = re.compile(
    r"\b(?:User\s+[A-Z0-9]+|Researcher\s+\d+|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b"
)


def _parse_user_name(text: str) -> Optional[str]:
    m = _EN_NAME_RE.search(text)
    if m:
        return m.group(0).strip()
    # Skip tokens that already matched affiliation patterns
    clean = re.sub("|".join(_AFFILIATION_PATTERNS), "", text)
    m = _KO_NAME_RE.search(clean)
    return m.group(0).strip() if m else None


# ---------------------------------------------------------------------------
# Single-row regex fallback parser
# ---------------------------------------------------------------------------

def _parse_row_text(row_text: str, avg_confidence: float) -> dict:
    """Build a record dict from a single row's joined text using regex heuristics."""
    record: dict = {
        "date":           _parse_date(row_text) or "",
        "equipment_name": _parse_equipment(row_text) or "",
        "user_name":      _parse_user_name(row_text) or "",
        "affiliation":    _parse_affiliation(row_text) or "",
        "start_time":     "",
        "end_time":       "",
        "duration":       "",
        "purpose":        "",
        "notes":          "",
        "confidence":     round(avg_confidence, 4),
        "review_status":  "",
    }

    start, end = _parse_time_range(row_text)
    record["start_time"] = start or ""
    record["end_time"]   = end   or ""
    if start and end:
        dur = calculate_duration(start, end)
        record["duration"] = dur if dur is not None else ""

    record["review_status"] = build_review_status(record, avg_confidence)
    return record


def _fmt_minutes(minutes: Optional[int]) -> str:
    """Format a minute count as 'Xh Ym' for display in notes, or '' if None."""
    if minutes is None:
        return ""
    h, m = divmod(minutes, 60)
    return f"{h}시간 {m}분" if h else f"{m}분"


def _finalise_record(record: dict, avg_confidence: float) -> dict:
    """Normalise times and compute duration / review status on a column-mapped record."""
    # Normalise time fields if they came from column assignment
    for field in ("start_time", "end_time"):
        raw = record.get(field, "")
        if raw:
            # Match HH:MM, HH.MM, HHMMб or Korean time tokens
            m = re.search(r"\d{1,2}[:.]\d{2}|\d{4}|\d{1,2}시(?:\s*\d{1,2}분)?", raw)
            if m:
                record[field] = _normalise_time_token(m.group(0)) or raw

    # If start_time is missing, scan non-date fields for a time token.
    # Exclude 'date' to avoid mistaking year digits (e.g. 2024) for a time.
    if not record.get("start_time"):
        scan_fields = [k for k in ("notes", "purpose", "affiliation", "equipment_name")
                       if record.get(k)]
        all_text = " ".join(str(record[k]) for k in scan_fields)
        # HH:MM or HH.MM only — avoid bare 4-digit matches that collide with years
        time_hits = re.findall(r"\d{1,2}[:.]\d{2}", all_text)
        normalised = [_normalise_time_token(t) for t in time_hits]
        normalised = [t for t in normalised if t]  # drop None
        end_val = record.get("end_time", "")
        candidates = [t for t in normalised if t != end_val]
        if candidates:
            record["start_time"] = candidates[0]

    # Full fallback: extract range from joined text when both fields empty
    if not record.get("start_time") and not record.get("end_time"):
        row_text = " ".join(str(v) for v in record.values())
        start, end = _parse_time_range(row_text)
        record["start_time"] = start or ""
        record["end_time"]   = end   or ""

    # If duration was assigned from a column, try to parse it as H:MM / minutes
    raw_dur = record.get("duration", "")
    if raw_dur and not str(raw_dur).lstrip("-").isdigit():
        parsed = parse_duration_string(str(raw_dur))
        record["duration"] = parsed if parsed is not None else raw_dur

    # Calculate from start/end when duration is still missing
    if not record.get("duration") and record.get("start_time") and record.get("end_time"):
        dur = calculate_duration(record["start_time"], record["end_time"])
        if dur is not None:
            record["duration"] = dur

    record.setdefault("confidence", round(avg_confidence, 4))
    record.setdefault("purpose", "")
    record.setdefault("notes", "")

    # Fill any missing output keys
    for key in ("date","equipment_name","user_name","affiliation",
                "start_time","end_time","duration","purpose","notes"):
        record.setdefault(key, "")

    record["review_status"] = build_review_status(record, avg_confidence)
    return record


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def parse_ocr_results(ocr_results: list[dict]) -> list[dict]:
    """
    Convert EasyOCR result list → list of structured record dicts.

    Strategy:
    - Group items into image rows by Y-coordinate.
    - If a header row is detected, build a column map and assign cells by X-position.
    - Otherwise, apply regex extraction on each row's joined text.
    - Rows that look like headers or are completely empty are skipped.
    """
    if not ocr_results:
        return []

    rows = group_ocr_by_row(ocr_results)
    if not rows:
        return []

    # --- Find the data-entry header row ---
    # Scan every row (not just the first) so equipment-info rows above the
    # actual column-label row are skipped automatically.
    column_map: list[tuple[float, float, str]] = []
    data_header_idx: int | None = None

    for i, row in enumerate(rows):
        if _is_data_entry_header(row):
            column_map = _build_column_map(row)
            data_header_idx = i
            break

    # Rows before the data-entry header are metadata (title, equipment info…)
    # and are excluded from record parsing.
    if data_header_idx is not None:
        data_rows = rows[data_header_idx + 1:]
    else:
        # No column-label header found — try every non-header row with regex
        data_rows = rows

    records: list[dict] = []

    for row_items in data_rows:
        if not row_items:
            continue

        # Skip any repeated header rows inside the data section
        if _is_data_entry_header(row_items) or _is_header_row(row_items):
            continue

        # Compute average confidence for this row
        confs = [r.get("confidence", 0.0) for r in row_items if r.get("confidence") is not None]
        avg_conf = sum(confs) / len(confs) if confs else 0.0

        row_text = " ".join(r.get("text", "").strip() for r in row_items)

        # Skip visually empty rows (e.g. just table borders read as "-" or "|")
        stripped = re.sub(r"[-|_\s]+", "", row_text)
        if len(stripped) < 2:
            continue

        if column_map:
            # Column-position based assignment
            partial = _assign_by_column(row_items, column_map)
            record  = _finalise_record(partial, avg_conf)
        else:
            # Pure regex fallback
            record = _parse_row_text(row_text, avg_conf)

        records.append(record)

    # If nothing was parsed, return a single "raw dump" record for review
    if not records:
        full_text = " ".join(r.get("text", "") for r in ocr_results)
        confs = [r.get("confidence", 0.0) for r in ocr_results]
        avg = sum(confs) / len(confs) if confs else 0.0
        records.append({
            "date": "", "equipment_name": "", "user_name": "", "affiliation": "",
            "start_time": "", "end_time": "", "duration": "",
            "purpose": "", "notes": full_text,
            "confidence": round(avg, 4), "review_status": "Needs Review",
        })

    return records
