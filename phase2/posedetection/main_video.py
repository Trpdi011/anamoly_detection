import cv2
import os

from ultralytics import YOLO

from pose_detection import draw_pose

# ==========================
# Load Model
# ==========================

model = YOLO(
    "yolov8n-pose.pt"
)

# ==========================
# Folders
# ==========================

VIDEO_FOLDER = "videos"

OUTPUT_FOLDER = "outputs"

os.makedirs(
    OUTPUT_FOLDER,
    exist_ok=True
)

# ==========================
# Process All Videos
# ==========================

for video_name in os.listdir(VIDEO_FOLDER):

    if not video_name.endswith(
        (".mp4", ".avi", ".mov")
    ):
        continue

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

    output_name = (
        os.path.splitext(
            video_name
        )[0]
        +
        "_output.mp4"
    )

    output_path = os.path.join(
        OUTPUT_FOLDER,
        output_name
    )

    fourcc = cv2.VideoWriter_fourcc(
        *"mp4v"
    )

    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )

    frame_count = 0

    # ======================
    # Frame Loop
    # ======================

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

        cv2.putText(
            frame,
            f"Persons: {person_count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        writer.write(
            frame
        )

        frame_count += 1

        if frame_count % 100 == 0:

            print(
                f"{frame_count} frames processed..."
            )

    cap.release()

    writer.release()

    print(
        f"Saved: {output_path}"
    )

print(
    "\nAll Videos Processed Successfully"
)