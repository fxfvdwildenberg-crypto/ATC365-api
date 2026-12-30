from __future__ import annotations

import json
import threading
import time
import tkinter as tk
from datetime import datetime, timezone
from tkinter import ttk, messagebox
from pathlib import Path

import cv2
from PIL import Image, ImageTk

from capture import ScreenCapture
from config import APP_NAME, CAPTURE_FPS, DATA_DIR, EVENTS_FILE, PREVIEW_MAX_HEIGHT, PREVIEW_MAX_WIDTH, YOLO_MODEL_PATH
from detector import AircraftDetector
from ocr import configure_tesseract, read_text_regions
from tracking import CentroidTracker


class TrackerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title(APP_NAME)
        self.root.geometry("1180x820")
        self.root.minsize(760, 560)

        self.capture = ScreenCapture()
        self.detector = AircraftDetector(YOLO_MODEL_PATH)
        self.tracker = CentroidTracker()
        self.ocr_available = configure_tesseract()
        self.running = False
        self.worker = None
        self.lock = threading.Lock()
        self.latest_frame = None
        self.latest_text = []
        self.latest_detections = []
        self.latest_error = None
        self.last_ocr = 0.0
        self.save_events = tk.BooleanVar(value=True)
        self.enable_ocr = tk.BooleanVar(value=self.ocr_available)

        DATA_DIR.mkdir(exist_ok=True)
        self._build_ui()
        self._refresh_monitors()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self._render_loop()

    def _build_ui(self):
        self.root.configure(bg="#10151d")
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#10151d")
        style.configure("TLabel", background="#10151d", foreground="#e8edf5")
        style.configure("TButton", padding=7)
        style.configure("TCheckbutton", background="#10151d", foreground="#e8edf5")

        header = ttk.Frame(self.root, padding=12)
        header.pack(fill="x")
        ttk.Label(header, text="ATC365  /  SCREEN TRACKER", font=("Segoe UI", 16, "bold")).pack(side="left")
        self.status = ttk.Label(header, text="STOPPED", foreground="#e0b84c")
        self.status.pack(side="right")

        controls = ttk.Frame(self.root, padding=(12, 0, 12, 10))
        controls.pack(fill="x")
        ttk.Label(controls, text="Monitor").pack(side="left")
        self.monitor = ttk.Combobox(controls, state="readonly", width=18)
        self.monitor.pack(side="left", padx=(7, 12))
        self.monitor.bind("<<ComboboxSelected>>", self._monitor_changed)

        self.start_button = ttk.Button(controls, text="Start tracking", command=self.start)
        self.start_button.pack(side="left", padx=4)
        self.stop_button = ttk.Button(controls, text="Stop", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=4)
        ttk.Checkbutton(controls, text="OCR text reading", variable=self.enable_ocr).pack(side="left", padx=12)
        ttk.Checkbutton(controls, text="Save events", variable=self.save_events).pack(side="left", padx=4)

        body = ttk.Frame(self.root, padding=(12, 0, 12, 12))
        body.pack(fill="both", expand=True)
        self.preview = tk.Label(body, bg="#080b10", fg="#8995a5", text="Press Start tracking to capture your screen")
        self.preview.pack(fill="both", expand=True)

        footer = ttk.Frame(self.root, padding=(12, 0, 12, 12))
        footer.pack(fill="x")
        self.info = ttk.Label(footer, text=self._startup_info())
        self.info.pack(anchor="w")
        self.output = tk.Text(footer, height=7, bg="#080b10", fg="#cbd5e1", insertbackground="white",
                              relief="flat", font=("Consolas", 9), wrap="word")
        self.output.pack(fill="x", pady=(7, 0))
        self._log("Prototype ready. Aircraft detection requires a PTFS-trained models/aircraft.pt file.")

    def _startup_info(self):
        detector = "YOLO model loaded" if self.detector.available else "Aircraft model not installed"
        ocr = "Tesseract ready" if self.ocr_available else "Tesseract not found"
        return f"{detector}  |  {ocr}  |  Local processing only"

    def _refresh_monitors(self):
        count = len(self.capture.monitors)
        values = [f"Monitor {i}" for i in range(1, count + 1)]
        self.monitor["values"] = values
        self.monitor.current(0 if values else -1)

    def _monitor_changed(self, _event=None):
        self.capture.monitor_index = max(1, self.monitor.current() + 1)

    def _log(self, message):
        self.output.insert("end", f"[{datetime.now().strftime('%H:%M:%S')}] {message}\n")
        self.output.see("end")

    def start(self):
        if self.running:
            return
        self.running = True
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.status.configure(text="RUNNING", foreground="#55d69e")
        self.worker = threading.Thread(target=self._process_loop, daemon=True)
        self.worker.start()

    def stop(self):
        self.running = False
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.status.configure(text="STOPPED", foreground="#e0b84c")

    def _write_event(self, event):
        if not self.save_events.get():
            return
        event["timestamp"] = datetime.now(timezone.utc).isoformat()
        with EVENTS_FILE.open("a", encoding="utf-8") as file:
            file.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _process_loop(self):
        delay = 1.0 / max(1, CAPTURE_FPS)
        while self.running:
            started = time.monotonic()
            try:
                frame = self.capture.grab()
                aircraft_boxes = self.detector.detect(frame)
                tracks = self.tracker.update(aircraft_boxes)
                text_regions = []
                if self.enable_ocr.get() and self.ocr_available and time.monotonic() - self.last_ocr >= 1.0:
                    text_regions = read_text_regions(frame)
                    self.last_ocr = time.monotonic()

                with self.lock:
                    self.latest_frame = frame
                    self.latest_text = text_regions
                    self.latest_detections = [(t.track_id, t.box) for t in tracks]

                for item in text_regions:
                    self._write_event({"type": "ocr_text", "text": item["text"], "confidence": item["confidence"], "box": item["box"]})
                for track in tracks:
                    self._write_event({"type": "aircraft_track", "track_id": track.track_id, "box": track.box, "missed_frames": track.missed})
            except Exception as exc:
                self.latest_error = str(exc)
            elapsed = time.monotonic() - started
            time.sleep(max(0.01, delay - elapsed))

    def _render_loop(self):
        with self.lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
            text_regions = list(self.latest_text)
            detections = list(self.latest_detections)

        if frame is not None:
            for track_id, (x1, y1, x2, y2) in detections:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 220, 150), 2)
                cv2.putText(frame, f"Aircraft {track_id}", (x1, max(20, y1 - 7)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (70, 220, 150), 2)
            for item in text_regions:
                x1, y1, x2, y2 = item["box"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (220, 180, 60), 1)
            h, w = frame.shape[:2]
            scale = min(PREVIEW_MAX_WIDTH / w, PREVIEW_MAX_HEIGHT / h, 1.0)
            if scale < 1:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.preview.configure(image=photo, text="")
            self.preview.image = photo

        if self.latest_error:
            self.status.configure(text="ERROR", foreground="#ff7777")
            self._log(self.latest_error)
            self.latest_error = None
        self.root.after(150, self._render_loop)

    def close(self):
        self.running = False
        try:
            self.capture.close()
        finally:
            self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = TrackerApp(root)
    root.mainloop()
