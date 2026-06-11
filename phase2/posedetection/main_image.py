import cv2
import os

from ultralytics import YOLO

from pose_detection import (
    draw_pose
)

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

    print(
        f"Processing: {image_name}"
    )

    # ======================
    # Pose Detection
    # ======================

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

    # ======================
    # Person Count
    # ======================

    person_count = len(
        keypoints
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

    # ======================
    # Save Output
    # ======================

    filename = os.path.splitext(
        image_name
    )[0]

    output_path = os.path.join(
        OUTPUT_FOLDER,
        f"{filename}_output.jpg"
    )

    cv2.imwrite(
        output_path,
        frame
    )

    print(
        f"Saved: {output_path}"
    )

print(
    "\nAll Images Processed Successfully"
)