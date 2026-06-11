import cv2
import numpy as np
from sklearn.cluster import DBSCAN

# Tunable Parameters
EPS_DISTANCE = 120
MIN_PEOPLE_IN_CLUSTER = 3


def detect_crowd_formation(frame, persons):

    """
    persons:
    [
        (track_id, center_x, center_y)
    ]
    """

    cluster_count = 0
    crowd_alert = False

    if len(persons) < MIN_PEOPLE_IN_CLUSTER:
        return frame, cluster_count, crowd_alert

    points = np.array([
        [x, y]
        for _, x, y in persons
    ])

    clustering = DBSCAN(
        eps=EPS_DISTANCE,
        min_samples=MIN_PEOPLE_IN_CLUSTER
    )

    labels = clustering.fit_predict(points)

    unique_labels = set(labels)

    for label in unique_labels:

        if label == -1:
            continue

        cluster_points = points[
            labels == label
        ]

        cluster_count += 1

        if len(cluster_points) >= MIN_PEOPLE_IN_CLUSTER:

            crowd_alert = True

            x_min = int(cluster_points[:, 0].min())
            y_min = int(cluster_points[:, 1].min())

            x_max = int(cluster_points[:, 0].max())
            y_max = int(cluster_points[:, 1].max())

            cv2.rectangle(
                frame,
                (x_min - 20, y_min - 20),
                (x_max + 20, y_max + 20),
                (0, 0, 255),
                3
            )

            cv2.putText(
                frame,
                f"CROWD {label}",
                (x_min, y_min - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

    return frame, cluster_count, crowd_alert