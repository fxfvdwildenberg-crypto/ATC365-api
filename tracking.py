from __future__ import annotations

from dataclasses import dataclass
from math import hypot


@dataclass
class Track:
    track_id: int
    box: tuple[int, int, int, int]
    center: tuple[int, int]
    missed: int = 0


class CentroidTracker:
    """Small dependency-free tracker for short gaps between detections."""

    def __init__(self, max_distance: float = 90, max_missed: int = 8):
        self.max_distance = max_distance
        self.max_missed = max_missed
        self._next_id = 1
        self.tracks: dict[int, Track] = {}

    @staticmethod
    def _center(box):
        x1, y1, x2, y2 = box
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def update(self, boxes: list[tuple[int, int, int, int]]) -> list[Track]:
        centers = [self._center(b) for b in boxes]
        unmatched = set(self.tracks)
        updated: dict[int, Track] = {}

        # Greedy nearest-neighbour matching; intentionally simple for v0.
        pairs = []
        for box_index, center in enumerate(centers):
            for track_id, track in self.tracks.items():
                distance = hypot(center[0] - track.center[0], center[1] - track.center[1])
                if distance <= self.max_distance:
                    pairs.append((distance, box_index, track_id))
        used_boxes = set()
        for _, box_index, track_id in sorted(pairs):
            if box_index in used_boxes or track_id not in unmatched:
                continue
            used_boxes.add(box_index)
            unmatched.remove(track_id)
            updated[track_id] = Track(track_id, boxes[box_index], centers[box_index], 0)

        for index, box in enumerate(boxes):
            if index in used_boxes:
                continue
            track_id = self._next_id
            self._next_id += 1
            updated[track_id] = Track(track_id, box, centers[index], 0)

        for track_id in unmatched:
            old = self.tracks[track_id]
            old.missed += 1
            if old.missed <= self.max_missed:
                updated[track_id] = old

        self.tracks = updated
        return list(self.tracks.values())
