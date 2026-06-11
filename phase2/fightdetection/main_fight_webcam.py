import cv2

from ultralytics import YOLO

from fight_detection_webcam import detect_fight

# =====================================
# Load YOLO
# =====================================

model = YOLO(
    "yolov8n.pt"
)

# =====================================
# Webcam
# =====================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print(
        "Cannot open webcam"
    )

    exit()

# =====================================
# Main Loop
# =====================================

while True:

    ret, frame = cap.read()

    if not ret:

        break

    results = model.track(

        frame,

        persist=True,

        classes=[0],

        verbose=False

    )

    tracked_people = []

    if (

        results[0].boxes is not None

        and

        results[0].boxes.id is not None

    ):

        boxes = (

            results[0]
            .boxes
            .xyxy
            .cpu()
            .numpy()

        )

        ids = (

            results[0]
            .boxes
            .id
            .cpu()
            .numpy()
            .astype(int)

        )

        for box, track_id in zip(
            boxes,
            ids
        ):

            x1, y1, x2, y2 = box

            center_x = int(
                (x1 + x2) / 2
            )

            center_y = int(
                (y1 + y2) / 2
            )

            tracked_people.append(

                (
                    track_id,

                    (
                        center_x,
                        center_y
                    )

                )

            )

            cv2.rectangle(

                frame,

                (
                    int(x1),
                    int(y1)
                ),

                (
                    int(x2),
                    int(y2)
                ),

                (
                    0,
                    255,
                    0
                ),

                2

            )

            cv2.putText(

                frame,

                f"ID {track_id}",

                (
                    int(x1),
                    int(y1) - 10
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.6,

                (
                    0,
                    255,
                    0
                ),

                2

            )

    status, score = detect_fight(
        tracked_people
    )

    color = (
        0,
        255,
        0
    )

    if status == "FIGHT DETECTED":

        color = (
            0,
            0,
            255
        )

    cv2.putText(

        frame,

        status,

        (20, 50),

        cv2.FONT_HERSHEY_SIMPLEX,

        1,

        color,

        3

    )

    cv2.putText(

        frame,

        f"Score: {score}",

        (20, 100),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.8,

        (
            255,
            255,
            0
        ),

        2

    )

    cv2.imshow(

        "Fight Detection Webcam",

        frame

    )

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break

# =====================================
# Cleanup
# =====================================

cap.release()

cv2.destroyAllWindows()