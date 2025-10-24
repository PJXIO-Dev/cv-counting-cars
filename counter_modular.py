from __future__ import annotations
import argparse
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List
import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont

Point = Tuple[int, int]
Line = Tuple[Point, Point]

BLUE = (255, 0, 0)
RED = (0, 0, 255)
ORANGE = (0, 140, 255)

@dataclass
class AppConfig:
    weights_path: str = "./yolov8m.pt"
    input_video: str = "./detection-counter.mp4"
    output_video: str = "./detection-counter.out.mp4"
    start_seconds: float = 29.0
    font_path: str = "DejaVuSans.ttf"
    font_size: int = 24
    line: Line = ((300, 400), (1100, 400))
    conf: float = 0.25
    iou: float = 0.45
    classes: Optional[List[int]] = None

def load_model(weights_path: str) -> YOLO:
    return YOLO(weights_path)

def init_video_io(input_path: str, output_path: str, start_seconds: float):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open input video: {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(fps * start_seconds))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    return cap, out, fps

def segment_intersection_test(p0: Point, p1: Point, q0: Point, q1: Point) -> bool:
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    o1 = orient(p0, p1, q0)
    o2 = orient(p0, p1, q1)
    o3 = orient(q0, q1, p0)
    o4 = orient(q0, q1, p1)
    if (o1 > 0 and o2 < 0 or o1 < 0 and o2 > 0) and (o3 > 0 and o4 < 0 or o3 < 0 and o4 > 0):
        return True
    return False

def center_of_bbox(xyxy: np.ndarray) -> Point:
    x1, y1, x2, y2 = xyxy.astype(int)
    return ((x1 + x2) // 2, (y1 + y2) // 2)

def process_frame(frame, model: YOLO, memory: Dict[int, Point], count_line: Line, conf: float, iou: float, classes: Optional[List[int]] = None):
    crossed = 0
    results = model.track(frame, conf=conf, iou=iou, classes=classes, persist=True, verbose=False)
    if not results:
        return frame, 0, memory
    result = results[0]
    if not hasattr(result, "boxes") or result.boxes is None:
        return frame, 0, memory
    boxes = result.boxes
    if not hasattr(boxes, "id") or boxes.id is None:
        return frame, 0, memory
    ids = boxes.id.int().cpu().numpy()
    xyxys = boxes.xyxy.cpu().numpy()
    for i, track_id in enumerate(ids):
        xyxy = xyxys[i]
        x1, y1, x2, y2 = xyxy.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), BLUE, 2)
        center = center_of_bbox(xyxy)
        if track_id in memory:
            prev_center = memory[track_id]
            if segment_intersection_test(prev_center, center, count_line[0], count_line[1]):
                crossed += 1
        memory[track_id] = center
    cv2.line(frame, count_line[0], count_line[1], RED, 4)
    return frame, crossed, memory

def draw_text_bgr(frame_bgr, text, xy, font_path, font_size, bgr):
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(font_path, font_size)
    except OSError:
        font = ImageFont.load_default()
    draw.text(xy, text, font=font, fill=(bgr[2], bgr[1], bgr[0]))
    frame_bgr[:] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

def render_hud(frame, total_count: int, font_path: str, font_size: int):
    cv2.putText(frame, f"Count: {total_count}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 2.0, BLUE, 3, cv2.LINE_AA)
    draw_text_bgr(frame, "©msabbahi", (50, 80), font_path, font_size, ORANGE)
    return frame

def run(config: AppConfig) -> None:
    model = load_model(config.weights_path)
    cap, out, fps = init_video_io(config.input_video, config.output_video, config.start_seconds)
    memory: Dict[int, Point] = {}
    total = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame, add, memory = process_frame(frame, model, memory, config.line, config.conf, config.iou, config.classes)
        total += add
        frame = render_hud(frame, total, config.font_path, config.font_size)
        out.write(frame)
        cv2.imshow("Car Counter", frame)
        if cv2.waitKey(10) & 0xFF == ord("q"):
            break
    cap.release()
    out.release()
    cv2.destroyAllWindows()

def cli(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="YOLO line-crossing counter")
    parser.add_argument("--weights", default="./yolov8m.pt")
    parser.add_argument("--input", default="./detection-counter.mp4")
    parser.add_argument("--output", default="./detection-counter.out.mp4")
    parser.add_argument("--start-seconds", type=float, default=29.0)
    parser.add_argument("--font-path", default="DejaVuSans.ttf")
    parser.add_argument("--font-size", type=int, default=80)
    parser.add_argument("--line", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--classes", nargs="*", type=int)
    args = parser.parse_args(argv)
    line = ((300, 400), (1100, 400))
    if args.line:
        line = ((args.line[0], args.line[1]), (args.line[2], args.line[3]))
    config = AppConfig(
        weights_path=args.weights,
        input_video=args.input,
        output_video=args.output,
        start_seconds=args.start_seconds,
        font_path=args.font_path,
        font_size=args.font_size,
        line=line,
        conf=args.conf,
        iou=args.iou,
        classes=args.classes,
    )
    run(config)

if __name__ == "__main__":
    cli()
