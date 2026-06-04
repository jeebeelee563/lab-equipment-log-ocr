"""Convert a DataFrame to an Excel file returned as BytesIO for Streamlit."""

import io
import pandas as pd
from openpyxl.utils import get_column_letter
from openpyxl.styles import PatternFill, Font


# Columns that should be highlighted when the row needs review
_REVIEW_FILL = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
_HEADER_FONT = Font(bold=True)


def dataframe_to_excel(df: pd.DataFrame) -> bytes:
    """
    Serialise *df* to an xlsx file in memory and return the raw bytes.

    - Column widths are auto-fitted to content (capped at 50 chars).
    - Rows where review_status == 'Needs Review' are highlighted yellow.
    - Korean and English text is preserved via openpyxl's UTF-8 handling.
    """
    output = io.BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Lab Log")
        workbook = writer.book
        worksheet = writer.sheets["Lab Log"]

        # --- Bold header row ---
        for cell in worksheet[1]:
            cell.font = _HEADER_FONT

        # --- Auto column width ---
        for col_idx, col_name in enumerate(df.columns, start=1):
            col_letter = get_column_letter(col_idx)
            max_len = max(
                len(str(col_name)),
                df[col_name].astype(str).map(len).max() if len(df) > 0 else 0,
            )
            worksheet.column_dimensions[col_letter].width = min(max_len + 4, 50)

        # --- Highlight rows that need review ---
        if "review_status" in df.columns:
            review_col_idx = list(df.columns).index("review_status") + 1
            for row_idx, value in enumerate(df["review_status"], start=2):
                if str(value).strip() == "Needs Review":
                    for col_idx in range(1, len(df.columns) + 1):
                        worksheet.cell(row=row_idx, column=col_idx).fill = _REVIEW_FILL

    return output.getvalue()
