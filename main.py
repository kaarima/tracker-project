from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Optional, Tuple

import cv2

# Allow running from the repo root as well as from inside tracker-project/.
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from detector import HOGPersonDetector
from tracker import Tracker
from utils import FPSTimer, color_for_id, draw_bbox, draw_label, draw_trajectory


def _open_capture(source: str) -> cv2.VideoCapture:
    # If it's an int, treat as webcam index.
    try:
        idx = int(source)
        return cv2.VideoCapture(idx)
    except ValueError:
        return cv2.VideoCapture(source)


def _make_writer(
    output_path: Path,
    frame_size: Tuple[int, int],
    fps: float,
) -> cv2.VideoWriter:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(output_path), fourcc, float(max(1.0, fps)), frame_size)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real-Time Multi-Object Tracking Under Occlusion (HOG + distance tracker)")
    p.add_argument("--source", default="0", help="Webcam index (e.g. 0) or path to a video file")
    p.add_argument("--dist-thresh", type=float, default=80.0, help="Max center distance for matching (pixels)")
    p.add_argument("--max-missed", type=int, default=10, help="Keep tracks alive for this many missed frames")
    p.add_argument("--traj-len", type=int, default=30, help="Trajectory history length (points)")
    p.add_argument("--save", default="", help="Optional output video path (e.g. outputs/out.mp4)")
    p.add_argument("--no-display", action="store_true", help="Run without showing a window (still can save)")
    p.add_argument("--resize-width", type=int, default=960, help="Resize frames to this width (0 disables)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    cap = _open_capture(args.source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    detector = HOGPersonDetector()
    tracker = Tracker(dist_threshold=args.dist_thresh, max_missed=args.max_missed, max_history=args.traj_len)
    fps_timer = FPSTimer()

    writer: Optional[cv2.VideoWriter] = None
    out_path = Path(args.save) if args.save else None

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break

        # Optional resize for speed and consistent thresholding.
        if args.resize_width and args.resize_width > 0:
            h, w = frame.shape[:2]
            if w != args.resize_width:
                new_w = int(args.resize_width)
                new_h = int(h * (new_w / float(w)))
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        boxes = detector.detect(frame)
        tracks = tracker.update(boxes)

        # Draw results.
        for tid, trk in tracks.items():
            color = color_for_id(tid)
            draw_bbox(frame, trk.bbox, color)

            x, y, w, h = trk.bbox
            label = f"ID {tid}"
            if trk.missed > 0:
                label += f" (missed {trk.missed})"
            draw_label(frame, label, (x, y), color)

            draw_trajectory(frame, trk.history, color)

        fps = fps_timer.tick()
        if fps > 0:
            draw_label(frame, f"FPS: {fps:.1f}", (10, 30), (255, 255, 255), scale=0.7, thickness=2)

        # Lazy init writer once we know frame size.
        if out_path and writer is None:
            frame_h, frame_w = frame.shape[:2]
            src_fps = cap.get(cv2.CAP_PROP_FPS)
            writer = _make_writer(out_path, (frame_w, frame_h), fps=src_fps if src_fps and src_fps > 0 else 30.0)

        if writer is not None:
            writer.write(frame)

        if not args.no_display:
            cv2.imshow("Tracking (press Q to quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

