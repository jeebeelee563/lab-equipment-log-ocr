# lab-equipment-log-ocr

A Streamlit web app that converts lab equipment usage log images into Excel files using OCR.

## Overview

Lab equipment usage records are often handwritten or printed on paper forms.
This app lets you photograph those forms, extract the data via OCR, review and
correct the results in an interactive table, and download a clean Excel file.

**Primary record language:** Korean.
**Mixed Korean-English records are fully supported** — equipment names, user
names, company suffixes (Inc., Co., Ltd., (주), 주식회사), and time formats
in both languages are recognised and preserved.

**OCR for handwriting is imperfect.** This app is designed as a semi-automated
review workflow: low-confidence results are flagged as "Needs Review" so you
can manually correct them before exporting.

## Features

- Upload one or more JPG / PNG images
- Image preprocessing (contrast enhancement, denoising, adaptive thresholding)
- Korean + English OCR via [EasyOCR](https://github.com/JaidedAI/EasyOCR)
- Structured parsing: date, equipment name, user, affiliation, time range, duration, purpose, notes
- Fuzzy matching against configurable equipment and user lists ([RapidFuzz](https://github.com/maxbachmann/RapidFuzz))
- In-browser table editing with `st.data_editor` before download
- Excel export with auto-column widths and highlighted review rows

## Project structure

```
lab-equipment-log-ocr/
├── app.py                     # Streamlit entry point
├── requirements.txt
├── config/
│   ├── equipment_list.csv     # Predefined equipment names (Korean + English)
│   └── user_list.csv          # Predefined user names (Korean + English)
├── src/
│   ├── image_preprocessing.py
│   ├── ocr.py
│   ├── parser.py
│   ├── fuzzy_matcher.py
│   ├── excel_writer.py
│   └── utils.py
├── samples/
│   └── sample_usage_log.csv   # Synthetic sample data only
└── output/                    # Local output directory (git-ignored)
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/lab-equipment-log-ocr.git
cd lab-equipment-log-ocr
```

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
source .venv/bin/activate      # macOS / Linux
.venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> EasyOCR will automatically download the Korean and English model weights on
> first run (~200 MB).  An internet connection is required on first launch.

## Running the app

```bash
streamlit run app.py
```

Open the URL shown in the terminal (usually `http://localhost:8501`).

## Configuration

Edit the CSV files to match your lab's actual equipment and users:

- `config/equipment_list.csv` — one equipment name per row, Korean and/or English
- `config/user_list.csv` — one user name per row, Korean and/or English

Fuzzy matching will automatically suggest corrections when OCR output is close
to a name in these lists.

## Sample data

`samples/sample_usage_log.csv` contains **synthetic, fictional data only**.
No real persons, institutions, or equipment records are included.

## Privacy notice

> **Do not upload real lab records, personal information, institutional
> documents, research data, or confidential equipment usage logs to GitHub.**
>
> The `output/` directory and `*.xlsx` files are excluded by `.gitignore`.
> Keep sensitive images in a local `input_images/` or `uploads/` folder,
> which is also git-ignored.

## Disclaimer

Users must review and verify all extracted data before using the Excel output.
OCR results — especially from handwritten records — may contain errors.
This tool is provided as a convenience aid and does not guarantee data accuracy.

## License

MIT — see [LICENSE](LICENSE).
