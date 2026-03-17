# Real-Time Multi-Object Tracking Under Occlusion (Python + OpenCV)

## Problem statement
In real video, people can **overlap**, walk behind each other, or briefly disappear (**occlusion**). A tracker should keep the same ID for each person over time, even if detections drop for a few frames.

This project is a clean, modular mini system that:
- Detects humans in real-time using OpenCV **HOGDescriptor**
- Tracks multiple people across frames
- Assigns consistent IDs
- Handles short occlusions by keeping tracks alive for a few frames
- Re-identifies after short disappearance using **distance-based matching**

## Project structure
```
tracker-project/
  main.py       # video loop + visualization
  detector.py   # HOG person detector
  tracker.py    # Track/Tracker (ID assignment + occlusion handling)
  utils.py      # helpers (NMS, drawing, FPS)
  README.md
```

## Approach (high level)
1. **Detect** people each frame with HOG.
2. **Associate** detections to existing tracks using nearest **center distance**.
3. **Occlusion handling**: if a track gets no match, increment its `missed` counter, but keep it alive up to `max_missed` frames.
4. **Re-identification after short gaps**: when the person re-appears near the old position (within the distance threshold), the tracker matches it back to the same ID.

Bonus features included:
- **Trajectory drawing** per track
- **FPS counter**
- Optional **output video saving**

## Requirements
- Python 3.9+ recommended

Install dependencies:
```bash
pip install opencv-python numpy
```

## How to run
From inside `tracker-project/`:

### Webcam (default camera)
```bash
python main.py
```

### Choose another webcam index
```bash
python main.py --source 1
```

### Run on a video file
```bash
python main.py --source path/to/video.mp4
```

### Save output video
```bash
python main.py --save outputs/out.mp4
```

### Useful tuning knobs
- `--dist-thresh`: matching threshold in pixels (increase if IDs break too easily, decrease if IDs swap)
- `--max-missed`: how long to keep a track without detections (increase for longer occlusions)
- `--resize-width`: resize for speed (lower = faster, but less accurate)

Example:
```bash
python main.py --dist-thresh 90 --max-missed 12 --resize-width 800 --save outputs/out.mp4
```

## Limitations (important)
This is a **simple** tracker meant to be clear and educational.
- **ID switches** can happen when two people cross closely, because center-distance is ambiguous.
- **Scale changes** (person moving toward camera) can break distance thresholds.
- **Long occlusions** will delete the track and assign a new ID when the person returns.
- HOG can miss detections in low light, motion blur, small people, or unusual poses.

## Future improvements
- Add a **Kalman Filter** (motion model) to predict positions during occlusion and reduce jitter.
- Use appearance embeddings + strong association (e.g. **Deep SORT**) to reduce ID switches.
- Use a stronger detector (lightweight DNN) for improved detection recall.
- Use Hungarian matching (optimal assignment) when the number of tracks grows.

