"""Count vehicles that cross a line in a video, using YOLO tracking and OpenCV."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

Point = Tuple[int, int]
Line = Tuple[Point, Point]

BLUE = (255, 0, 0)
RED = (0, 0, 255)
GREEN = (120, 235, 130)
ORANGE = (0, 140, 255)
WHITE = (255, 255, 255)

VEHICLE_CLASSES = [2, 3, 5, 7]  # COCO ids: car, motorcycle, bus, truck
FORGET_AFTER_FRAMES = 300  # drop tracks that have not been seen for this long
FLASH_FRAMES = 8  # how long the line stays green after a crossing


@dataclass
class AppConfig:
    weights_path: str = "./yolov8m.pt"
    input_video: str = "./detection-counter.mp4"
    output_video: str = "./detection-counter.out.mp4"
    start_seconds: float = 0.0
    font_path: str = "DejaVuSans.ttf"
    font_size: int = 24
    line: Optional[Line] = None  # None: across the picture, at 75% of its height
    conf: float = 0.25
    iou: float = 0.45
    classes: Optional[List[int]] = field(default_factory=lambda: list(VEHICLE_CLASSES))
    csv_path: Optional[str] = None
    display: bool = True


@dataclass
class Crossing:
    """One vehicle crossing the line."""

    track_id: int
    label: str
    direction: str  # "in" or "out"


def load_model(weights_path: str):
    from ultralytics import (
        YOLO,
    )  # imported here so the counting logic can be tested without it

    return YOLO(weights_path)


def init_video_io(input_path: str, output_path: str, start_seconds: float):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open input video: {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if start_seconds > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fps * start_seconds))
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(
        output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    return cap, out, fps, (width, height)


def default_line(width: int, height: int) -> Line:
    y = int(height * 0.75)
    return (0, y), (width - 1, y)


def side_of_line(a: Point, b: Point, p: Point) -> bool:
    """True if ``p`` is on the positive side of the line through ``a`` and ``b``.

    A point exactly on the line belongs to the negative side. Every point is
    therefore on exactly one side, so a vehicle whose center lands on the line
    in one frame is still counted when it leaves the line in a later frame.
    """
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0


def segment_intersection_test(p0: Point, p1: Point, q0: Point, q1: Point) -> bool:
    """True if the step from ``p0`` to ``p1`` crosses the segment ``q0``-``q1``."""
    changes_side = side_of_line(q0, q1, p0) != side_of_line(q0, q1, p1)
    within_segment = side_of_line(p0, p1, q0) != side_of_line(p0, p1, q1)
    return changes_side and within_segment


def center_of_bbox(xyxy: np.ndarray) -> Point:
    x1, y1, x2, y2 = (int(v) for v in xyxy)
    return (x1 + x2) // 2, (y1 + y2) // 2


class LineCounter:
    """Counts each tracked vehicle once, when its center crosses the line.

    "in" means towards the bottom of the picture, "out" means towards the top.
    For a vertical line, "in" means towards the left and "out" towards the right.
    """

    def __init__(self, line: Line) -> None:
        self.line: Line = tuple(
            sorted(line)
        )  # same directions, whichever way the line was given
        self.by_direction: Counter = Counter()
        self.by_label: Counter = Counter()
        self._last_center: Dict[int, Point] = {}
        self._last_seen: Dict[int, int] = {}
        self._counted: set[int] = set()
        self._frame = 0

    @property
    def total(self) -> int:
        return sum(self.by_direction.values())

    def update(self, tracks: List[Tuple[int, str, Point]]) -> List[Crossing]:
        """Process one frame of ``(track_id, label, center)`` and return the new crossings."""
        self._frame += 1
        crossings: List[Crossing] = []
        for track_id, label, center in tracks:
            previous = self._last_center.get(track_id)
            self._last_center[track_id] = center
            self._last_seen[track_id] = self._frame
            if previous is None or track_id in self._counted:
                continue
            if segment_intersection_test(previous, center, *self.line):
                direction = "in" if side_of_line(*self.line, center) else "out"
                self._counted.add(track_id)
                self.by_direction[direction] += 1
                self.by_label[label] += 1
                crossings.append(Crossing(track_id, label, direction))
        self._forget_old_tracks()
        return crossings

    def _forget_old_tracks(self) -> None:
        old = [
            i
            for i, seen in self._last_seen.items()
            if self._frame - seen > FORGET_AFTER_FRAMES
        ]
        for track_id in old:
            del self._last_center[track_id], self._last_seen[track_id]
            self._counted.discard(track_id)


def track_frame(frame, model, conf: float, iou: float, classes: Optional[List[int]]):
    """Run tracking on one frame and return ``(track_id, label, box)`` for every vehicle."""
    results = model.track(
        frame, conf=conf, iou=iou, classes=classes, persist=True, verbose=False
    )
    if not results or results[0].boxes is None or results[0].boxes.id is None:
        return []
    boxes = results[0].boxes
    ids = boxes.id.int().cpu().tolist()
    labels = [model.names[c] for c in boxes.cls.int().cpu().tolist()]
    return list(zip(ids, labels, boxes.xyxy.cpu().numpy()))


def process_frame(
    frame,
    model,
    counter: LineCounter,
    conf: float,
    iou: float,
    classes: Optional[List[int]] = None,
):
    tracks = track_frame(frame, model, conf, iou, classes)
    for _, _, xyxy in tracks:
        x1, y1, x2, y2 = (int(v) for v in xyxy)
        cv2.rectangle(frame, (x1, y1), (x2, y2), BLUE, 2)
    return frame, counter.update(
        [(i, label, center_of_bbox(xyxy)) for i, label, xyxy in tracks]
    )


def load_font(font_path: str, size: int):
    try:
        return ImageFont.truetype(font_path, size)
    except OSError:
        return ImageFont.load_default()


def draw_text_bgr(frame_bgr, text, xy, font, bgr):
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(img).text(xy, text, font=font, fill=(bgr[2], bgr[1], bgr[0]))
    frame_bgr[:] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def render_hud(frame, counter: LineCounter, font, flash: bool = False):
    """Draw the line, the counts on a dark panel, and the signature."""
    cv2.line(frame, *counter.line, GREEN if flash else RED, 4, cv2.LINE_AA)
    panel = frame[16:136, 16:336]
    panel[:] = (panel * 0.35).astype(np.uint8)
    cv2.putText(
        frame,
        f"Count: {counter.total}",
        (32, 72),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.6,
        WHITE,
        3,
        cv2.LINE_AA,
    )
    directions = f"in {counter.by_direction['in']}   out {counter.by_direction['out']}"
    cv2.putText(
        frame,
        directions,
        (34, 116),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        WHITE,
        2,
        cv2.LINE_AA,
    )
    height = frame.shape[0]
    draw_text_bgr(
        frame, "©msabbahi", (20, height - 20 - getattr(font, "size", 12)), font, ORANGE
    )
    return frame


def write_csv(path: str, rows: List[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["seconds", "track_id", "vehicle", "direction", "total"]
        )
        writer.writeheader()
        writer.writerows(rows)


def run(config: AppConfig) -> LineCounter:
    model = load_model(config.weights_path)
    cap, out, fps, (width, height) = init_video_io(
        config.input_video, config.output_video, config.start_seconds
    )
    counter = LineCounter(config.line or default_line(width, height))
    font = load_font(config.font_path, config.font_size)
    rows: List[dict] = []
    frame_index, flash_until = 0, -1
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame, crossings = process_frame(
                frame, model, counter, config.conf, config.iou, config.classes
            )
            seconds = round(config.start_seconds + frame_index / fps, 2)
            for i, c in enumerate(crossings):
                total = counter.total - len(crossings) + i + 1
                rows.append(
                    dict(
                        seconds=seconds,
                        track_id=c.track_id,
                        vehicle=c.label,
                        direction=c.direction,
                        total=total,
                    )
                )
            if crossings:
                flash_until = frame_index + FLASH_FRAMES
            frame = render_hud(frame, counter, font, flash=frame_index <= flash_until)
            out.write(frame)
            frame_index += 1
            if config.display:
                cv2.imshow("Vehicle Counter", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        out.release()
        if config.display:
            cv2.destroyAllWindows()
    if config.csv_path:
        write_csv(config.csv_path, rows)
    print(
        f"Counted {counter.total} vehicles (in {counter.by_direction['in']}, out {counter.by_direction['out']})"
    )
    for label, count in counter.by_label.most_common():
        print(f"  {label}: {count}")
    print(f"Video saved to {config.output_video}")
    return counter


def cli(argv: Optional[List[str]] = None) -> None:
    defaults = AppConfig()
    parser = argparse.ArgumentParser(
        description="Count vehicles that cross a line in a video."
    )
    parser.add_argument("--weights", default=defaults.weights_path)
    parser.add_argument("--input", default=defaults.input_video)
    parser.add_argument("--output", default=defaults.output_video)
    parser.add_argument("--start-seconds", type=float, default=defaults.start_seconds)
    parser.add_argument("--font-path", default=defaults.font_path)
    parser.add_argument("--font-size", type=int, default=defaults.font_size)
    parser.add_argument(
        "--line",
        nargs=4,
        type=int,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="default: across the picture, at 75%% of its height",
    )
    parser.add_argument("--conf", type=float, default=defaults.conf)
    parser.add_argument("--iou", type=float, default=defaults.iou)
    parser.add_argument(
        "--classes",
        nargs="*",
        type=int,
        default=defaults.classes,
        help="COCO class ids (default: car, motorcycle, bus, truck)",
    )
    parser.add_argument(
        "--csv", help="save every crossing (time, vehicle, direction) to this file"
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="do not open a window, for servers and scripts",
    )
    args = parser.parse_args(argv)
    line = (
        ((args.line[0], args.line[1]), (args.line[2], args.line[3]))
        if args.line
        else None
    )
    run(
        AppConfig(
            weights_path=args.weights,
            input_video=args.input,
            output_video=args.output,
            start_seconds=args.start_seconds,
            font_path=args.font_path,
            font_size=args.font_size,
            line=line,
            conf=args.conf,
            iou=args.iou,
            classes=args.classes or None,
            csv_path=args.csv,
            display=not args.no_display,
        )
    )


if __name__ == "__main__":
    cli()
