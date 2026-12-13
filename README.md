# people tracker

tracks people in video and keeps their IDs when they walk behind each other. OpenCV HOG, no deep learning needed.

people overlap, hide behind each other, disappear for a sec. the tracker tries to remember who's who anyway.

## how

1. **find** people in each frame with HOG
2. **match** them to the people from before by how close their centers are
3. **don't panic** if someone vanishes: keep their ID alive for a few frames
4. **welcome back**: if they show up near where they were, same ID

also draws their paths, shows FPS, and can save the video.

## files

```
main.py       # video loop + drawing
detector.py   # HOG person detector
tracker.py    # IDs and the "where did you go" logic
utils.py      # NMS, drawing, FPS
```

## run

```bash
pip install opencv-python numpy

python main.py                              # webcam
python main.py --source 1                   # another webcam
python main.py --source path/to/video.mp4   # a video
python main.py --save outputs/out.mp4       # save the result
```

knobs:
- `--dist-thresh`: how close counts as "same person", in pixels. IDs breaking? go up. IDs swapping? go down
- `--max-missed`: how many frames someone can hide before they're forgotten
- `--resize-width`: smaller = faster but worse

```bash
python main.py --dist-thresh 90 --max-missed 12 --resize-width 800 --save outputs/out.mp4
```

## not perfect (it's simple on purpose)

- two people crossing close can swap IDs. they look the same to a dot
- someone walking toward the camera gets bigger and can break the distance check
- hide too long and you come back as a new person
- HOG struggles with low light, blur, small people and weird poses

## maybe later

- Kalman filter, to guess where people are while hidden
- appearance features (like Deep SORT) to stop ID swaps
- a better (small DNN) detector
- Hungarian matching when there are lots of people
