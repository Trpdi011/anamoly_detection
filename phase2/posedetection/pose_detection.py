import cv2

# COCO Skeleton Connections

SKELETON = [
    (0,1),
(0,2),
(1,3),
(2,4),

    (5, 7),
    (7, 9),

    (6, 8),
    (8, 10),

    (5, 6),

    (5, 11),
    (6, 12),

    (11, 12),

    (11, 13),
    (13, 15),

    (12, 14),
    (14, 16)

]


def draw_pose(frame, keypoints):

    for person in keypoints:

        # Draw Keypoints

        for point in person:

            x = int(point[0])
            y = int(point[1])
            conf = point[2]

            if conf > 0.5:

                cv2.circle(
                    frame,
                    (x, y),
                    4,
                    (0, 255, 0),
                    -1
                )

        # Draw Skeleton

        for p1, p2 in SKELETON:

            if (
                person[p1][2] > 0.5 and
                person[p2][2] > 0.5
            ):

                x1 = int(person[p1][0])
                y1 = int(person[p1][1])

                x2 = int(person[p2][0])
                y2 = int(person[p2][1])

                cv2.line(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (255, 0, 0),
                    2
                )

    return frame