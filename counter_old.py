import cv2
import numpy as np
from ultralytics import YOLO
from PIL import Image, ImageDraw, ImageFont

model = YOLO("./yolov8m.pt")

line = [(300, 400), (1100, 400)]
counter = 0
memory = {}

cap = cv2.VideoCapture("./detection-counter.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)
cap.set(cv2.CAP_PROP_POS_FRAMES, int(fps * 29))
font = ImageFont.truetype("DejaVuSans.ttf", 24) 

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"MJPG")
out = cv2.VideoWriter("/home/cv-sse/Downloads/my-counter2.avi", fourcc, fps, (width, height))


def draw_text(img, text, pos):
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    draw.text(pos, text, font=font, fill=(133, 53, 53)) 

    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True, classes=[2, 3, 5, 7], tracker="bytetrack.yaml")

    if results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            track_id = int(box.id[0]) if box.id is not None else 0
            cls = int(box.cls[0])

            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)

            if track_id not in memory:
                memory[track_id] = cy

            prev_y = memory[track_id]

            if prev_y < line[0][1] and cy >= line[0][1]:
                counter += 1

            memory[track_id] = cy

            cv2.rectangle(frame, (x1, y1), (x2, y2), (237, 38, 38), 2)


    cv2.line(frame, line[0], line[1], (0, 0, 255), 2)
    cv2.putText(frame, f"Count: {counter}", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (237, 38, 38), 2)
    

    frame = draw_text(frame, "©msabbahi", (50, 70))

    out.write(frame)
    
    cv2.imshow("Car Counter", frame)
    if cv2.waitKey(10) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
