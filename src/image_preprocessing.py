"""Image preprocessing to improve OCR accuracy on lab log photos."""

import cv2
import numpy as np
from PIL import Image, ImageEnhance
import io
from typing import Tuple


def preprocess_image(uploaded_file) -> Tuple[Image.Image, np.ndarray]:
    """
    Preprocess an uploaded image for OCR.

    Returns:
        display_image: PIL Image suitable for Streamlit st.image()
        ocr_array:     NumPy uint8 array (grayscale, denoised) for EasyOCR
    """
    # Read bytes into PIL then convert to RGB to normalise channels
    raw_bytes = uploaded_file.read()
    pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")

    # --- Contrast enhancement ---
    try:
        enhancer = ImageEnhance.Contrast(pil_img)
        pil_img = enhancer.enhance(1.5)
    except Exception as e:
        print(f"[preprocess] Contrast enhancement skipped: {e}")

    # Convert to OpenCV BGR for subsequent steps
    cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # --- Grayscale ---
    try:
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    except Exception as e:
        print(f"[preprocess] Grayscale conversion failed: {e}")
        gray = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2GRAY)

    # --- Denoising ---
    try:
        denoised = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)
    except Exception as e:
        print(f"[preprocess] Denoising skipped: {e}")
        denoised = gray

    # --- Adaptive thresholding (helps with uneven lighting in photos) ---
    try:
        thresh = cv2.adaptiveThreshold(
            denoised, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=31,
            C=10,
        )
    except Exception as e:
        print(f"[preprocess] Adaptive threshold skipped: {e}")
        thresh = denoised

    # Build a displayable RGB image from the processed grayscale for the UI
    display_array = cv2.cvtColor(thresh, cv2.COLOR_GRAY2RGB)
    display_image = Image.fromarray(display_array)

    return display_image, thresh
