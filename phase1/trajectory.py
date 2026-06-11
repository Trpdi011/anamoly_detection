import cv2

track_history = {}

def update_trajectory(track_id, center_x, center_y):

    if track_id not in track_history:

        track_history[track_id] = []

    track_history[track_id].append(
        (center_x, center_y)
    )

    if len(track_history[track_id]) > 50:

        track_history[track_id].pop(0)

def draw_trajectory(frame):

    for track_id, points in track_history.items():

        for i in range(1, len(points)):

            cv2.line(
                frame,
                points[i - 1],
                points[i],
                (255, 0, 0),
                2
            )

    return frame