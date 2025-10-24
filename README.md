# vehicle-counter

A single-file YOLO + OpenCV line-crossing counter that draws blue detection boxes, a red counting line, a blue count text, and a Unicode © watermark using a TrueType font.

## Requirements
- Python 3.11+
- Poetry
- OpenCV, Ultralytics YOLO, Pillow (installed by Poetry)

## Setup
```bash
poetry install
```

## Run
```bash
poetry run python counter_modular.py --weights ./yolov8m.pt --input ./detection-counter.mp4 --output ./detection-counter.out.mp4 --font-path "/System/Library/Fonts/Supplemental/Arial Unicode.ttf" --font-size 24 --line 300 400 1100 400
```

## What it does
- Loads YOLO weights and tracks objects with stable IDs.
- Counts an object when its center moves across the configured line.
- Renders the HUD:
  - `Count: N` using `cv2.putText` in blue.
  - `©msabbahi` rendered in-place with a TrueType font via PIL to support Unicode.
  - Red counting line.

## CLI options
- `--weights` path to YOLO weights.
- `--input` path to input video.
- `--output` path to save processed video.
- `--start-seconds` start offset in seconds.
- `--font-path` TTF file to render the Unicode watermark.
- `--font-size` font size for the watermark.
- `--line X1 Y1 X2 Y2` counting line coordinates.
- `--conf`, `--iou`, `--classes` forwarded to YOLO.

## Notes
Use a font that includes © glyphs (e.g., Arial Unicode, DejaVu Sans). If you see a missing-glyph rectangle, switch the `--font-path` to a font that supports it.
