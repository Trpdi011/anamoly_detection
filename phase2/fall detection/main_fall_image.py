
import sys
import os

from ultralytics import YOLO

sys.path.append(
    os.path.abspath(
        "../posedetection"
    )
)
import os
import cv2
from pose_detection import draw_pose
from fall_detection import detect_fall

# ==========================
# Load Model
# ==========================

model = YOLO(
    "yolov8n-pose.pt"
)

# ==========================
# Folders
# ==========================

IMAGE_FOLDER = "images"

OUTPUT_FOLDER = "outputs"

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)

# ==========================
# Process Images
# ==========================

for image_name in os.listdir(
    IMAGE_FOLDER
):

    image_path = os.path.join(
        IMAGE_FOLDER,
        image_name
    )

    frame = cv2.imread(
        image_path
    )

    if frame is None:
        continue

    results = model(
        frame,
        verbose=False
    )

    keypoints = (
        results[0]
        .keypoints
        .data
        .cpu()
        .numpy()
    )

    frame = draw_pose(
        frame,
        keypoints
    )

    person_count = len(
        keypoints
    )

    # ======================
    # Fall Detection
    # ======================

    for person in keypoints:

        fall_detected, angle = (
            detect_fall(person)
        )

        if fall_detected:

            cv2.putText(
                frame,
                "FALL DETECTED",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                3
            )

        else:

            cv2.putText(
                frame,
                "NORMAL",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                3
            )

        cv2.putText(
            frame,
            f"Angle: {int(angle)}",
            (20, 130),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

    cv2.putText(
        frame,
        f"Persons: {person_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    output_path = os.path.join(
        OUTPUT_FOLDER,
        os.path.splitext(
            image_name
        )[0]
        + "_output.jpg"
    )

    cv2.imwrite(
        output_path,
        frame
    )

    print(
        f"Saved: {output_path}"
    )

print(
    "\nFall Detection Completed"
)