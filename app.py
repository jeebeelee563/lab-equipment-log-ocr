"""
lab-equipment-log-ocr — Streamlit app
---------------------------------------
Converts lab equipment usage log images (JPG/PNG) into a reviewable
table and exports the result as an Excel file.

Primary record language: Korean.  Mixed Korean-English records are supported.
OCR is imperfect (especially for handwriting) — this is a semi-automated
workflow where the user reviews and corrects the table before downloading.
"""

import io
import pandas as pd
import streamlit as st

from src.image_preprocessing import preprocess_image
from src.ocr import run_ocr
from src.parser import parse_ocr_results
from src.fuzzy_matcher import apply_fuzzy_matching
from src.excel_writer import dataframe_to_excel
from src.utils import resolve_ditto_marks, COLUMN_LABELS_KO

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Lab Equipment Log OCR",
    page_icon="🔬",
    layout="wide",
)

st.title("🔬 Lab Equipment Log OCR")
st.markdown(
    """
    Upload one or more lab equipment usage log images (JPG / PNG).
    The app will extract text via OCR, parse it into structured records,
    and let you review and edit the table before downloading the Excel file.

    > **Privacy notice:** Do not upload real lab records, personal data,
    > institutional documents, or confidential equipment usage logs.
    """
)

# ---------------------------------------------------------------------------
# Output columns order
# ---------------------------------------------------------------------------
OUTPUT_COLUMNS = [
    "date", "equipment_name", "user_name", "affiliation",
    "start_time", "end_time", "duration",
    "purpose", "notes",
    "confidence", "review_status",
    "equipment_match_score", "user_match_score",
]


def _ensure_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add any missing output columns with empty string defaults."""
    for col in OUTPUT_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[OUTPUT_COLUMNS]


# ---------------------------------------------------------------------------
# File uploader
# ---------------------------------------------------------------------------
uploaded_files = st.file_uploader(
    "Upload log images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
    help="Select one or more images of handwritten or printed lab usage logs.",
)

all_records: list[dict] = []

if uploaded_files:
    for uploaded_file in uploaded_files:
        st.divider()
        st.subheader(f"Processing: {uploaded_file.name}")

        col_orig, col_proc = st.columns(2)

        # Reset stream position so both preprocess and display can read it
        uploaded_file.seek(0)

        with col_orig:
            st.markdown("**Original image**")
            st.image(uploaded_file, use_container_width=True)

        # Reset again before preprocessing reads the bytes
        uploaded_file.seek(0)

        with st.spinner("이미지 전처리 중…"):
            try:
                display_img, ocr_array = preprocess_image(uploaded_file)
            except Exception as e:
                st.error(f"Image preprocessing failed: {e}")
                continue

        with col_proc:
            st.markdown("**Preprocessed image**")
            st.image(display_img, use_container_width=True)

        # --- OCR ---
        with st.spinner("OCR 실행 중 (잠시 기다려주세요)…"):
            try:
                ocr_output = run_ocr(ocr_array)
            except Exception as e:
                st.error(f"OCR failed: {e}")
                continue

        with st.expander("Raw OCR text", expanded=False):
            st.text(ocr_output.get("raw_text", "(no text extracted)"))

        # --- Parse ---
        ocr_results = ocr_output.get("results", [])
        if not ocr_results:
            st.warning("No text was detected in this image.")
            continue

        parsed_rows = parse_ocr_results(ocr_results)

        # --- Fuzzy matching ---
        matched_rows = [apply_fuzzy_matching(row) for row in parsed_rows]
        all_records.extend(matched_rows)

    # -----------------------------------------------------------------------
    # Combined editable table
    # -----------------------------------------------------------------------
    if all_records:
        st.divider()
        st.header("추출 결과 확인 및 수정")
        st.markdown(
            "**검토상태**가 **Needs Review**인 행은 노란색으로 표시됩니다. "
            "다운로드 전에 직접 수정해주세요."
        )

        df = pd.DataFrame(all_records)
        df = _ensure_columns(df)

        # Replace ditto marks (" / 〃) with the value from the row above
        df = resolve_ditto_marks(df)

        # Show review count (before column rename so key stays consistent)
        needs_review = (df["review_status"] == "Needs Review").sum()
        if needs_review:
            st.warning(f"검토 필요 항목: {needs_review}행 — 다운로드 전에 확인 및 수정해주세요.")
        else:
            st.success("모든 행이 자동 검증을 통과했습니다.")

        # Rename columns to Korean for display and Excel export
        df_ko = df.rename(columns=COLUMN_LABELS_KO)

        edited_df = st.data_editor(
            df_ko,
            use_container_width=True,
            num_rows="dynamic",
            key="main_editor",
        )

        # --- Download ---
        st.divider()
        st.subheader("엑셀 다운로드")

        try:
            excel_bytes = dataframe_to_excel(edited_df)
            st.download_button(
                label="엑셀 파일 다운로드 (.xlsx)",
                data=excel_bytes,
                file_name="장비사용기록.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        except Exception as e:
            st.error(f"엑셀 내보내기 실패: {e}")

else:
    st.info("Upload one or more images above to get started.")

    # Show sample structure so the user knows what to expect
    with st.expander("Sample output format", expanded=True):
        sample_path = "samples/sample_usage_log.csv"
        try:
            sample_df = pd.read_csv(sample_path, encoding="utf-8")
            st.dataframe(sample_df, use_container_width=True)
        except Exception:
            st.markdown("*(sample file not found)*")
