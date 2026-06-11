import cv2
import tkinter as tk
from ultralytics import YOLO

from trajectory import (
    update_trajectory,
    draw_trajectory
)

from restricted_area import (
    draw_restricted_area,
    check_intrusion
)

from crowd_formation import (
    detect_crowd_formation
)

from camera_tampering import (
    detect_camera_tampering
)

# ==========================
# Load Model
# ==========================

model = YOLO("yolov8n.pt")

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
    "Crowd Monitoring",
    cv2.WINDOW_NORMAL
)

cv2.setWindowProperty(
    "Crowd Monitoring",
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

# ==========================
# Main Loop
# ==========================

while True:

    persons = []

    ret, frame = cap.read()

    if not ret:
        break

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False
    )

    person_count = 0

    if results[0].boxes.id is not None:

        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()

        for box, track_id, cls in zip(
            boxes,
            ids,
            classes
        ):

            # Person Only

            if int(cls) != 0:
                continue

            person_count += 1

            x1, y1, x2, y2 = map(int, box)

            track_id = int(track_id)

            center_x = int((x1 + x2) / 2)
            center_y = int((y1 + y2) / 2)

            # Store Person Center

            persons.append(
                (
                    track_id,
                    center_x,
                    center_y
                )
            )

            # Trajectory History
            # (kept for future use)

            update_trajectory(
                track_id,
                center_x,
                center_y
            )

            # Restricted Area Check

            intrusion = check_intrusion(
                center_x,
                center_y
            )

            box_color = (0, 255, 0)

            if intrusion:

                box_color = (0, 0, 255)

                cv2.putText(
                    frame,
                    f"ALERT: ID {track_id}",
                    (x1, y1 - 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            # Bounding Box

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                box_color,
                2
            )

            # ID Label

            cv2.putText(
                frame,
                f"ID:{track_id}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

    # ==========================
    # Crowd Formation
    # ==========================

    frame, cluster_count, crowd_alert = detect_crowd_formation(
        frame,
        persons
    )

    # ==========================
    # Crowd Density
    # ==========================

    if person_count <= 5:

        density = "LOW"

    elif person_count <= 15:

        density = "MEDIUM"

    else:

        density = "HIGH"

    # ==========================
    # Display Statistics
    # ==========================

    cv2.putText(
        frame,
        f"Persons: {person_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Density: {density}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    cv2.putText(
        frame,
        f"Clusters: {cluster_count}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 0),
        2
    )

    # ==========================
    # Crowd Alert
    # ==========================

    if crowd_alert:

        cv2.putText(
            frame,
            "OVERCROWD",
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

    # ==========================
    # Restricted Area Overlay
    # ==========================

    frame = draw_restricted_area(frame)

    # ==========================
    # Camera Tampering
    # ==========================

    tampering_alert = detect_camera_tampering(
        frame
    )

    if tampering_alert:

        cv2.putText(
            frame,
            tampering_alert,
            (20, 220),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

    # ==========================
    # Fullscreen Display
    # ==========================

    display_frame = cv2.resize(
        frame,
        (SCREEN_W, SCREEN_H)
    )

    cv2.imshow(
        "Crowd Monitoring",
        display_frame
    )

    # ==========================
    # Exit
    # ==========================

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ==========================
# Cleanup
# ==========================

cap.release()
cv2.destroyAllWindows()