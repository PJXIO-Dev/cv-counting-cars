# vehicle-counter

Counts vehicles that cross a line in a video, using YOLO tracking and OpenCV. Everything is in one file: `counter_modular.py`.

![Demo Preview](https://dl.dropboxusercontent.com/scl/fi/r64mak6g5kavbgdmn88na/counter-demo.gif?rlkey=j6tlxycarlwwsg6rrcogy7odl)

## What it does

- Finds cars, motorcycles, buses and trucks, and follows each one with a stable ID.
- Counts a vehicle once, when its center crosses the line.
- Counts each direction separately: `in` is towards the bottom of the picture, `out` is towards the top.
- Can save every crossing (time, vehicle type, direction) to a CSV file.

## Checked result

On a [25-second motorway clip](https://commons.wikimedia.org/wiki/File:Motorway_A40_-_on_bridge_above_the_traffic.webm) (Kathinka Engels, CC BY 3.0) with the line `60 560 1000 560`, the program counts **27** vehicles. A count by eye also gives 27. This is one short daytime clip, not an accuracy benchmark.

## Setup

Requires Python 3.11 or 3.12 and [Poetry](https://python-poetry.org/).

```bash
poetry install
```

The YOLO model is downloaded on the first run. To download it yourself:

```bash
wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m.pt
```

## Run

```bash
poetry run python counter_modular.py --input traffic.mp4 --output counted.mp4 --line 60 560 1000 560 --csv crossings.csv
```

Press `q` in the window to stop early. On a server without a screen, add `--no-display`.

## Options

| Option | Meaning | Default |
| --- | --- | --- |
| `--input`, `--output` | Video to read, video to save | `detection-counter.mp4`, `detection-counter.out.mp4` |
| `--line X1 Y1 X2 Y2` | Counting line, in pixels | Across the picture, at 75% of its height |
| `--csv FILE` | Save every crossing | Off |
| `--no-display` | Do not open a window | Window on |
| `--classes` | COCO class ids to count | `2 3 5 7` (car, motorcycle, bus, truck) |
| `--start-seconds` | Skip the start of the video | `0` |
| `--weights` | YOLO model file | `yolov8m.pt` |
| `--conf`, `--iou` | YOLO thresholds | `0.25`, `0.45` |

## Tests

The counting logic has tests that need no model and no video:

```bash
poetry run pytest
```

## Known limits

- A vehicle that is lost and found again on the way gets a new ID. It is still counted once if it crosses the line only once.
- Put the line where vehicles are clearly visible, not far away where they are small or overlap.

## License

The code of this project has the [MIT License](LICENSE). It uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which has its own license (AGPL-3.0).
