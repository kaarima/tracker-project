from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from utils import BBox, bbox_center, euclidean


@dataclass
class Track:
    id: int
    bbox: BBox
    missed: int = 0
    history: List[Tuple[int, int]] = field(default_factory=list)

    def update(self, bbox: BBox, max_history: int = 30) -> None:
        self.bbox = bbox
        self.missed = 0
        cx, cy = bbox_center(bbox)
        self.history.append((int(cx), int(cy)))
        if len(self.history) > max_history:
            self.history = self.history[-max_history:]

    def mark_missed(self) -> None:
        self.missed += 1


class Tracker:
    """
    Simple multi-object tracker:
    - associates detections to tracks by nearest center distance
    - keeps tracks alive for `max_missed` frames (occlusion handling)
    - creates new tracks for unmatched detections
    """

    def __init__(
        self,
        dist_threshold: float = 80.0,
        max_missed: int = 10,
        max_history: int = 30,
    ) -> None:
        self.dist_threshold = float(dist_threshold)
        self.max_missed = int(max_missed)
        self.max_history = int(max_history)

        self._next_id = 1
        self.tracks: Dict[int, Track] = {}

    def update(self, detections: List[BBox]) -> Dict[int, Track]:
        """
        Update tracker with current-frame detections.
        Returns current active tracks (including temporarily missed ones).
        """
        if not self.tracks:
            for det in detections:
                self._start_track(det)
            return dict(self.tracks)

        track_ids = list(self.tracks.keys())
        track_centers = [bbox_center(self.tracks[tid].bbox) for tid in track_ids]
        det_centers = [bbox_center(b) for b in detections]

        matches = self._match(track_ids, track_centers, detections, det_centers)

        matched_tracks = set()
        matched_dets = set()

        for tid, det_idx in matches:
            self.tracks[tid].update(detections[det_idx], max_history=self.max_history)
            matched_tracks.add(tid)
            matched_dets.add(det_idx)

        # Unmatched tracks: increment missed counter.
        for tid in track_ids:
            if tid not in matched_tracks:
                self.tracks[tid].mark_missed()

        # Unmatched detections: start new tracks.
        for i, det in enumerate(detections):
            if i not in matched_dets:
                self._start_track(det)

        # Delete old tracks.
        to_delete = [tid for tid, trk in self.tracks.items() if trk.missed > self.max_missed]
        for tid in to_delete:
            del self.tracks[tid]

        return dict(self.tracks)

    def _start_track(self, bbox: BBox) -> None:
        tid = self._next_id
        self._next_id += 1
        trk = Track(id=tid, bbox=bbox, missed=0)
        trk.update(bbox, max_history=self.max_history)
        self.tracks[tid] = trk

    def _match(
        self,
        track_ids: List[int],
        track_centers: List[Tuple[float, float]],
        detections: List[BBox],
        det_centers: List[Tuple[float, float]],
    ) -> List[Tuple[int, int]]:
        """
        Greedy global matching:
        - compute all (track, det) distances
        - pick smallest distance pairs first
        - enforce dist_threshold and prevent double assignment
        """
        if not detections or not track_ids:
            return []

        pairs: List[Tuple[float, int, int]] = []
        for t_idx, tid in enumerate(track_ids):
            for d_idx in range(len(detections)):
                dist = euclidean(track_centers[t_idx], det_centers[d_idx])
                pairs.append((dist, tid, d_idx))

        pairs.sort(key=lambda x: x[0])

        used_tracks = set()
        used_dets = set()
        matches: List[Tuple[int, int]] = []

        for dist, tid, d_idx in pairs:
            if dist >= self.dist_threshold:
                # Because pairs are sorted, later distances for this track/det are >=,
                # but other tracks might still have smaller distances to other detections.
                continue
            if tid in used_tracks or d_idx in used_dets:
                continue
            used_tracks.add(tid)
            used_dets.add(d_idx)
            matches.append((tid, d_idx))

        return matches

