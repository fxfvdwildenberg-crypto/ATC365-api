from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import pytesseract

from config import TESSERACT_CMD


def configure_tesseract() -> bool:
    configured = Path(TESSERACT_CMD).exists()
    if configured:
        pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
        return True
    found = shutil.which("tesseract")
    if found:
        pytesseract.pytesseract.tesseract_cmd = found
        return True
    return False


def read_text_regions(frame):
    """Return visible text and bounding boxes from a captured BGR frame."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=1.25, fy=1.25, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    data = pytesseract.image_to_data(
        gray,
        config="--oem 1 --psm 11",
        output_type=pytesseract.Output.DICT,
    )

    results = []
    for i, raw in enumerate(data["text"]):
        value = raw.strip()
        try:
            confidence = float(data["conf"][i])
        except (TypeError, ValueError):
            confidence = -1
        if not value or confidence < 35:
            continue

        scale = 1.25
        x = int(data["left"][i] / scale)
        y = int(data["top"][i] / scale)
        w = int(data["width"][i] / scale)
        h = int(data["height"][i] / scale)
        results.append({
            "text": value,
            "confidence": round(confidence, 1),
            "box": (x, y, x + w, y + h),
        })
    return results
