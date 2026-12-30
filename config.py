from pathlib import Path

APP_NAME = "ATC365 Screen Tracker"
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"
EVENTS_FILE = DATA_DIR / "events.jsonl"

# Keep the initial prototype light on lower-powered PCs.
CAPTURE_FPS = 5
OCR_INTERVAL_SECONDS = 1.0
PREVIEW_MAX_WIDTH = 1100
PREVIEW_MAX_HEIGHT = 700

# Tesseract path can be overridden in the UI or by editing this value.
TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Optional local YOLO weights. The file is intentionally not bundled.
YOLO_MODEL_PATH = MODELS_DIR / "aircraft.pt"
