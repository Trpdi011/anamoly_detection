import cv2
import os

from ultralytics import YOLO

from fight_detection import (
    detect_fight
)

# =====================================
# Model
# =====================================

model = YOLO(
    "yolov8n.pt"
)

# =====================================
# Folders
# =====================================

VIDEO_FOLDER = "videos"

OUTPUT_FOLDER = "outputs"

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)

# =====================================

for video_name in os.listdir(
    VIDEO_FOLDER
):

    video_path = os.path.join(
        VIDEO_FOLDER,
        video_name
    )

    cap = cv2.VideoCapture(
        video_path
    )

    width = int(
        cap.get(
            cv2.CAP_PROP_FRAME_WIDTH
        )
    )

    height = int(
        cap.get(
            cv2.CAP_PROP_FRAME_HEIGHT
        )
    )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    output_path = os.path.join(

        OUTPUT_FOLDER,

        "output_" +
        video_name

    )

    writer = cv2.VideoWriter(

        output_path,

        cv2.VideoWriter_fourcc(
            *"mp4v"
        ),

        fps,

        (width, height)

    )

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

            results[0].boxes.id

            is not None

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

                cx = int(
                    (x1 + x2) / 2
                )

                cy = int(
                    (y1 + y2) / 2
                )

                tracked_people.append(

                    (
                        track_id,

                        (
                            cx,
                            cy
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

                    0.5,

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

        if status == (
            "FIGHT DETECTED"
        ):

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

        writer.write(
            frame
        )

        cv2.imshow(
            "Fight Detection",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):

            break

    cap.release()

    writer.release()

cv2.destroyAllWindows()