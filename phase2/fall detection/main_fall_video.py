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
# Folders
# =====================================

VIDEO_FOLDER = "videos"
OUTPUT_FOLDER = "outputs"

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)

# =====================================
# Process All Videos
# =====================================

for video_name in os.listdir(VIDEO_FOLDER):

    video_path = os.path.join(
        VIDEO_FOLDER,
        video_name
    )

    print(
        f"\nProcessing: {video_name}"
    )

    cap = cv2.VideoCapture(
        video_path
    )

    if not cap.isOpened():

        print(
            f"Cannot open {video_name}"
        )

        continue

    # =====================================
    # Output Video
    # =====================================

    fps = int(
        cap.get(
            cv2.CAP_PROP_FPS
        )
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

    output_path = os.path.join(
        OUTPUT_FOLDER,
        os.path.splitext(
            video_name
        )[0]
        + "_output.mp4"
    )

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    # =====================================
    # Frame Loop
    # =====================================

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # =====================================
        # Pose Detection
        # =====================================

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

        status = "NORMAL"
        angle = 0

        # =====================================
        # Fall Detection
        # =====================================

        for person in keypoints:

            status, angle = detect_fall(
                person
            )

        # =====================================
        # Display
        # =====================================

        cv2.putText(
            frame,
            f"Persons: {person_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        color = (0, 255, 0)

        if status == "FALL DETECTED":

            color = (0, 0, 255)

        elif status == "LYING":

            color = (0, 255, 255)

        cv2.putText(
            frame,
            status,
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            3
        )

        cv2.putText(
            frame,
            f"Angle: {int(angle)}",
            (20, 140),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2
        )

        # =====================================
        # Save Frame
        # =====================================

        writer.write(
            frame
        )

        # =====================================
        # Show Frame
        # =====================================

        cv2.imshow(
            "Fall Detection",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):

            break

    # =====================================
    # Cleanup Per Video
    # =====================================

    writer.release()

    cap.release()

    print(
        f"Saved: {output_path}"
    )

# =====================================
# Final Cleanup
# =====================================

cv2.destroyAllWindows()

print(
    "\nAll Videos Processed Successfully"
)