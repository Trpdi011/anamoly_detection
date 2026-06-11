import cv2
import os
import sys

from ultralytics import YOLO

# =====================================
# Import Pose Module
# =====================================

sys.path.append(
    os.path.abspath(
        "../posedetection"
    )
)

from pose_detection import draw_pose
from fall_detection import detect_fall

# =====================================
# Load Model
# =====================================

model = YOLO(
    "../posedetection/yolov8n-pose.pt"
)

# =====================================
# Webcam
# =====================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Webcam not found")
    exit()

# =====================================
# Fullscreen Window
# =====================================

cv2.namedWindow(
    "Fall Detection Webcam",
    cv2.WINDOW_NORMAL
)

cv2.setWindowProperty(
    "Fall Detection Webcam",
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

# =====================================
# Main Loop
# =====================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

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

    status = "NO PERSON"
    angle = 0

    if person_count > 0:

        for person in keypoints:

            status, angle = detect_fall(
                person
            )

    # =====================================
    # Status Color
    # =====================================

    color = (0, 255, 0)

    if status == "FALL DETECTED":

        color = (0, 0, 255)

    elif status == "LYING":

        color = (0, 255, 255)

    # =====================================
    # Dashboard
    # =====================================

    cv2.rectangle(
        frame,
        (10, 10),
        (280, 140),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        f"Persons : {person_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Status : {status}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

    cv2.putText(
        frame,
        f"Angle : {int(angle)}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 0),
        2
    )

    # =====================================
    # Display
    # =====================================

    cv2.imshow(
        "Fall Detection Webcam",
        frame
    )

    key = cv2.waitKey(1)

    if key == ord("q"):
        break

# =====================================
# Cleanup
# =====================================

cap.release()

cv2.destroyAllWindows()