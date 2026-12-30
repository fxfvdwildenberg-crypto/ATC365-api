# ATC365 Screen Tracker

A free, local-first Windows prototype for reading and tracking aircraft visible on a PTFS screen.

> This is an early prototype. It does not yet identify every aircraft or reliably extract every flight value. Accuracy will depend on the screen layout, OCR quality, and a PTFS-specific detection model.

## Current prototype

- Select a monitor or capture a chosen screen region.
- Live preview of the captured screen.
- Optional Tesseract OCR to read visible text.
- Lightweight centroid tracking for detected text regions.
- JSONL event output for later ATC365 API integration.
- Optional YOLO aircraft detector support when a compatible local model is supplied.

All processing runs locally. No screenshots are uploaded and no paid AI API is used.

## Requirements

- Windows 10/11, 64-bit
- Python 3.10–3.12 recommended
- Tesseract OCR installed (optional, for OCR)
- A compatible YOLO model file (optional; not included)

## Setup

1. Install Python.
2. Install Tesseract OCR if OCR is required.
3. Open PowerShell in this folder.
4. Create and activate a virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

5. Start the tracker:

```powershell
python main.py
```

## Optional aircraft detector

Place a compatible custom-trained YOLO weights file at:

```
models/aircraft.pt
```

Then install the optional detector dependency:

```powershell
pip install ultralytics
```

The model must be trained or configured to detect aircraft in PTFS screenshots. A generic model is not guaranteed to recognize PTFS aircraft correctly. No model weights are bundled.

## Controls

- **Start / Stop**: begin or pause screen processing.
- **Monitor**: choose the screen to capture.
- **OCR**: enable or disable text recognition.
- **Save events**: append recognized text and tracking events to `data/events.jsonl`.

## Project layout

- `capture.py`: screen capture
- `ocr.py`: optional Tesseract OCR
- `tracking.py`: lightweight object tracking
- `detector.py`: optional local YOLO detector
- `main.py`: desktop UI and processing loop
- `config.py`: defaults

## Next development stages

1. Collect opt-in PTFS screenshots and label aircraft / callsign regions.
2. Train and validate a PTFS-specific detector.
3. Improve OCR with PTFS-specific text regions and confidence filtering.
4. Add motion-based aircraft tracking and identity matching.
5. Extract altitude, speed, and heading only when they are actually visible.
6. Define a versioned output contract for the ATC365 live radar/API.

## Privacy and limitations

Screen content is processed on the local PC. The prototype only reads pixels that are visible in the selected capture area. It cannot infer hidden aircraft data or guarantee identity when labels overlap or disappear. Keep the capture region focused on the PTFS game window.
