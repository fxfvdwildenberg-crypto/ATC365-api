from __future__ import annotations

from pathlib import Path


class AircraftDetector:
    """Optional YOLO adapter. Requires a PTFS-trained local weights file."""

    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        self.model = None
        self.error = None
        if not self.model_path.exists():
            self.error = "No models/aircraft.pt file found; aircraft detection is disabled."
            return
        try:
            from ultralytics import YOLO
            self.model = YOLO(str(self.model_path))
        except Exception as exc:
            self.error = f"Could not load local YOLO model: {exc}"

    @property
    def available(self):
        return self.model is not None

    def detect(self, frame):
        if not self.available:
            return []
        try:
            result = self.model.predict(frame, imgsz=640, conf=0.35, verbose=False, device="cpu")[0]
            boxes = []
            for item in result.boxes:
                x1, y1, x2, y2 = item.xyxy[0].tolist()
                boxes.append((int(x1), int(y1), int(x2), int(y2)))
            return boxes
        except Exception as exc:
            self.error = f"Detection failed: {exc}"
            return []
