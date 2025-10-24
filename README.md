# vehicle-counter

A single-file YOLO + OpenCV line-crossing counter.


![Demo Preview](https://www.dropbox.com/scl/fi/r64mak6g5kavbgdmn88na/counter-demo.gif?raw=1)




## Requirements
- Python 3.11+
- Poetry
- OpenCV, Ultralytics YOLO, Pillow (installed by Poetry)
- **YOLO model**  
  Download a pretrained YOLOv8 model from the [Ultralytics Model Zoo](https://github.com/ultralytics/ultralytics#models)  
  Example:
  ```bash
  wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8m.pt
## Setup
```bash
poetry install
```

## Run
```bash
poetry run python counter_modular.py 
```

## What it does
- Loads YOLO weights and tracks objects with stable IDs.
- Counts an object when its center moves across the configured line.


## CLI options
- `--weights` path to YOLO weights.
- `--input` path to input video.
- `--output` path to save processed video.
- `--start-seconds` start offset in seconds.
- `--font-path` TTF file to render the Unicode watermark.
- `--font-size` font size for the watermark.
- `--line X1 Y1 X2 Y2` counting line coordinates.
- `--conf`, `--iou`, `--classes` forwarded to YOLO.

## DEMO VIDEO
**[Download MP4 video](https://www.dropbox.com/scl/fi/<MP4_FILE_ID>/detection-counter.mp4?dl=1)**