import cv2
import tkinter as tk

from ultralytics import YOLO

from pose_detection import draw_pose

# ==========================
# Load Pose Model
# ==========================

model = YOLO(
    "yolov8n-pose.pt"
)

# ==========================
# Screen Resolution
# ==========================

root = tk.Tk()

SCREEN_W = root.winfo_screenwidth()
SCREEN_H = root.winfo_screenheight()

root.destroy()

# ==========================
# Camera
# ==========================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Camera not found")
    exit()

# ==========================
# Fullscreen Window
# ==========================

cv2.namedWindow(
    "Realtime Pose Detection",
    cv2.WINDOW_NORMAL
)

cv2.setWindowProperty(
    "Realtime Pose Detection",
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

# ==========================
# Main Loop
# ==========================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model(
        frame,
        verbose=False
    )

    if len(results) > 0:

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

    else:

        person_count = 0

    # ======================
    # Dashboard
    # ======================

    cv2.rectangle(
        frame,
        (10, 10),
        (220, 60),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        frame,
        f"Persons : {person_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1
    )

    # ======================
    # Fullscreen
    # ======================

    display_frame = cv2.resize(
        frame,
        (SCREEN_W, SCREEN_H)
    )

    cv2.imshow(
        "Realtime Pose Detection",
        display_frame
    )

    # ======================
    # Exit
    # ======================

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==========================
# Cleanup
# ==========================

cap.release()
cv2.destroyAllWindows()