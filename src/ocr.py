"""EasyOCR wrapper supporting Korean + English mixed text."""

# macOS Python does not include system CA certificates by default.
# Patching SSL to use certifi's bundle before importing easyocr prevents
# the "CERTIFICATE_VERIFY_FAILED" error when downloading model weights.
import os
import certifi
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())

import easyocr
import numpy as np
from typing import List, Dict, Any


# Module-level reader cache — initialising EasyOCR is expensive
_reader: easyocr.Reader | None = None


def _get_reader() -> easyocr.Reader:
    global _reader
    if _reader is None:
        # lang_list must include both Korean and English
        _reader = easyocr.Reader(["ko", "en"], gpu=False)
    return _reader


def run_ocr(image_array: np.ndarray) -> Dict[str, Any]:
    """
    Run EasyOCR on a preprocessed image array.

    Args:
        image_array: uint8 NumPy array (grayscale or RGB) from image_preprocessing.

    Returns:
        {
            "results": list of {"text": str, "confidence": float, "bbox": list},
            "raw_text": str   # all text joined with newlines
        }
    """
    reader = _get_reader()

    try:
        # detail=1 returns [[bbox, text, confidence], ...]
        raw_results = reader.readtext(image_array, detail=1, paragraph=False)
    except Exception as e:
        print(f"[ocr] EasyOCR failed: {e}")
        return {"results": [], "raw_text": ""}

    parsed: List[Dict[str, Any]] = []
    lines: List[str] = []

    for item in raw_results:
        try:
            bbox, text, conf = item
            text = text.strip()
            if not text:
                continue
            parsed.append({"text": text, "confidence": round(float(conf), 4), "bbox": bbox})
            lines.append(text)
        except Exception as e:
            print(f"[ocr] Skipping malformed OCR result {item}: {e}")

    return {
        "results": parsed,
        "raw_text": "\n".join(lines),
    }
