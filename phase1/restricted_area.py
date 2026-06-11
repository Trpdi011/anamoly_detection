import cv2
import numpy as np

RESTRICTED_ZONE = np.array([
    [200, 150],
    [500, 150],
    [500, 400],
    [200, 400]
], np.int32)


def draw_restricted_area(frame):

    cv2.polylines(
        frame,
        [RESTRICTED_ZONE],
        True,
        (0, 0, 255),
        3
    )

    cv2.putText(
        frame,
        "RESTRICTED AREA",
        (210, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )

    return frame


def check_intrusion(center_x, center_y):

    result = cv2.pointPolygonTest(
        RESTRICTED_ZONE,
        (center_x, center_y),
        False
    )

    return result >= 0