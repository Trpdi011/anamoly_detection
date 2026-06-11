import cv2
import numpy as np

DARK_THRESHOLD = 60
BRIGHT_THRESHOLD = 220
BLUR_THRESHOLD = 80


def detect_camera_tampering(frame):

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    alert_message = None

    # Brightness Check

    mean_intensity = np.mean(gray)

    if mean_intensity < DARK_THRESHOLD:

        alert_message = "CAMERA COVERED"

    elif mean_intensity > BRIGHT_THRESHOLD:

        alert_message = "CAMERA OVEREXPOSED"

    # Blur Check

    laplacian_var = cv2.Laplacian(
        gray,
        cv2.CV_64F
    ).var()

    if laplacian_var < BLUR_THRESHOLD:

        alert_message = "CAMERA BLURRED"

    return alert_message