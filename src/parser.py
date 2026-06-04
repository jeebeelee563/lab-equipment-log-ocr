"""
Parse raw OCR text into structured lab-log records.

Design notes:
- Korean is the default context but English names, company suffixes, and
  mixed Korean-English strings must be preserved as-is.
- No silent data invention: unknown fields are left blank and the row is
  flagged for human review.
"""

import re
from datetime import datetime
from typing import Optional

from src.utils import calculate_duration, build_review_status


# ---------------------------------------------------------------------------
# Date patterns
# ---------------------------------------------------------------------------
_DATE_PATTERNS = [
    # 2024-01-15, 2024.01.15, 2024/01/15
    (r"(\d{4})[-./](\d{1,2})[-./](\d{1,2})", "%Y-%m-%d"),
    # 24-01-15 (2-digit year)
    (r"(\d{2})[-./](\d{1,2})[-./](\d{1,2})", "%y-%m-%d"),
    # 2024년 01월 15일
    (r"(\d{4})년\s*(\d{1,2})월\s*(\d{1,2})일", "%Y-%m-%d"),
]


def _parse_date(text: str) -> Optional[str]:
    for pattern, _ in _DATE_PATTERNS:
        m = re.search(pattern, text)
        if m:
            parts = m.groups()
            try:
                if len(parts[0]) == 4:
                    return f"{parts[0]}-{int(parts[1]):02d}-{int(parts[2]):02d}"
                else:
                    year = 2000 + int(parts[0])
                    return f"{year}-{int(parts[1]):02d}-{int(parts[2]):02d}"
            except ValueError:
                pass
    return None


# ---------------------------------------------------------------------------
# Time / range patterns
# ---------------------------------------------------------------------------
# Captures HH:MM or HH시 [MM분] on both sides of a separator
_TIME_RANGE_PATTERNS = [
    # 14:00 - 15:00  /  14:00~15:00  /  14:00–15:00
    r"(\d{1,2}:\d{2})\s*[-~–]\s*(\d{1,2}:\d{2})",
    # 14시 00분 - 15시 00분  or  14시 - 15시
    r"(\d{1,2}시(?:\s*\d{1,2}분)?)\s*[-~–]\s*(\d{1,2}시(?:\s*\d{1,2}분)?)",
]


def _normalise_time_token(token: str) -> Optional[str]:
    """Convert '14:00', '14시', '14시 30분' → 'HH:MM'."""
    token = token.strip()
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", token)
    if m:
        return f"{int(m.group(1)):02d}:{m.group(2)}"
    m = re.fullmatch(r"(\d{1,2})시\s*(\d{1,2})?분?", token)
    if m:
        h = int(m.group(1))
        mm = int(m.group(2)) if m.group(2) else 0
        return f"{h:02d}:{mm:02d}"
    return None


def _parse_time_range(text: str):
    """Return (start_time, end_time) as 'HH:MM' strings, or (None, None)."""
    for pattern in _TIME_RANGE_PATTERNS:
        m = re.search(pattern, text)
        if m:
            start = _normalise_time_token(m.group(1))
            end = _normalise_time_token(m.group(2))
            if start and end:
                return start, end
    return None, None


# ---------------------------------------------------------------------------
# Affiliation / company name patterns
# ---------------------------------------------------------------------------
_AFFILIATION_PATTERNS = [
    r"\(주\)[가-힣A-Za-z0-9\s]+",              # (주)회사이름
    r"주식회사\s*[가-힣A-Za-z0-9\s]+",          # 주식회사 회사이름
    r"[가-힣A-Za-z0-9\s]+\(주\)",              # 회사이름(주)
    r"[A-Za-z][A-Za-z0-9\s]*\bInc\.",          # ABC Bio Inc.
    r"[A-Za-z][A-Za-z0-9\s]*\bCo\.,?\s*Ltd\.", # ABC Bio Co., Ltd.
    r"[A-Za-z][A-Za-z0-9\s]*\bLtd\.",          # SomeName Ltd.
    r"[A-Za-z][A-Za-z0-9\s]*\bLLC\b",
    r"[가-힣]+(?:대학교|연구소|연구원|기업|회사)",
]


def _parse_affiliation(text: str) -> Optional[str]:
    for pattern in _AFFILIATION_PATTERNS:
        m = re.search(pattern, text)
        if m:
            return m.group(0).strip()
    return None


# ---------------------------------------------------------------------------
# Equipment name hints (Korean + English terms)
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
# Korean full name: 2–4 Hangul chars
_KO_NAME_RE = re.compile(r"[가-힣]{2,4}")
# English name: "FirstName LastName" or "User A" / "Researcher 1"
_EN_NAME_RE = re.compile(r"\b(?:User\s+[A-Z]|Researcher\s+\d+|[A-Z][a-z]+\s+[A-Z][a-z]+)\b")


def _parse_user_name(text: str) -> Optional[str]:
    m = _EN_NAME_RE.search(text)
    if m:
        return m.group(0).strip()
    m = _KO_NAME_RE.search(text)
    if m:
        return m.group(0).strip()
    return None


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def parse_ocr_results(ocr_results: list[dict]) -> list[dict]:
    """
    Convert a list of OCR result dicts into structured record dicts.

    Each OCR result dict has keys: text, confidence, bbox.
    Returns a list of record dicts with all output columns.
    """
    if not ocr_results:
        return []

    # Aggregate all text and track the minimum confidence for the block
    full_text = " ".join(r.get("text", "") for r in ocr_results)
    confidences = [r.get("confidence", 0.0) for r in ocr_results if r.get("confidence")]
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

    record: dict = {
        "date": _parse_date(full_text) or "",
        "equipment_name": _parse_equipment(full_text) or "",
        "user_name": _parse_user_name(full_text) or "",
        "affiliation": _parse_affiliation(full_text) or "",
        "start_time": "",
        "end_time": "",
        "duration": "",
        "purpose": "",
        "notes": "",
        "confidence": round(avg_confidence, 4),
        "review_status": "",
    }

    start, end = _parse_time_range(full_text)
    record["start_time"] = start or ""
    record["end_time"] = end or ""

    if start and end:
        dur = calculate_duration(start, end)
        record["duration"] = dur if dur is not None else ""

    record["review_status"] = build_review_status(record, avg_confidence)
    return [record]
