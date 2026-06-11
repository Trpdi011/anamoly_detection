import math
from collections import defaultdict, deque
import numpy as np

# =====================================
# SETTINGS
# =====================================

TRACK_HISTORY = 30

FIGHT_SCORE_THRESHOLD = 12

FIGHT_CONFIRM_FRAMES = 8

# =====================================
# GLOBALS
# =====================================

track_history = defaultdict(
    lambda: deque(maxlen=TRACK_HISTORY)
)

pair_history = defaultdict(
    lambda: deque(maxlen=TRACK_HISTORY)
)

fight_frames = 0

# =====================================
# DISTANCE
# =====================================

def distance(p1, p2):

    return math.sqrt(

        (p1[0] - p2[0]) ** 2 +

        (p1[1] - p2[1]) ** 2

    )

# =====================================
# UPDATE TRACKS
# =====================================

def update_track(track_id, center):

    track_history[track_id].append(
        center
    )

# =====================================
# SPEEDS
# =====================================

def get_speeds(track_id):

    history = track_history[track_id]

    speeds = []

    if len(history) < 2:

        return speeds

    for i in range(
        1,
        len(history)
    ):

        speeds.append(

            distance(
                history[i],
                history[i - 1]
            )

        )

    return speeds

# =====================================
# VELOCITY BURST
# =====================================

def velocity_burst(track_id):

    speeds = get_speeds(track_id)

    if len(speeds) < 5:

        return 0

    std = np.std(speeds)

    if std > 8:

        return 3

    return 0

# =====================================
# MOTION CHAOS
# =====================================

def motion_chaos(track_id):

    history = track_history[track_id]

    if len(history) < 5:

        return 0

    angles = []

    for i in range(
        2,
        len(history)
    ):

        x1, y1 = history[i - 2]
        x2, y2 = history[i - 1]
        x3, y3 = history[i]

        v1 = np.array(
            [x2 - x1, y2 - y1]
        )

        v2 = np.array(
            [x3 - x2, y3 - y2]
        )

        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)

        if norm1 == 0 or norm2 == 0:

            continue

        cosine = np.dot(
            v1,
            v2
        ) / (norm1 * norm2)

        cosine = np.clip(
            cosine,
            -1,
            1
        )

        angle = math.degrees(
            math.acos(cosine)
        )

        angles.append(angle)

    if len(angles) == 0:

        return 0

    if np.mean(angles) > 70:

        return 4

    return 0

# =====================================
# DIRECTION CONFLICT
# =====================================

def direction_conflict(id1, id2):

    h1 = track_history[id1]
    h2 = track_history[id2]

    if len(h1) < 2 or len(h2) < 2:

        return 0

    v1 = np.array(

        [
            h1[-1][0] - h1[-2][0],
            h1[-1][1] - h1[-2][1]
        ]

    )

    v2 = np.array(

        [
            h2[-1][0] - h2[-2][0],
            h2[-1][1] - h2[-2][1]
        ]

    )

    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)

    if norm1 == 0 or norm2 == 0:

        return 0

    cosine = np.dot(
        v1,
        v2
    ) / (norm1 * norm2)

    if cosine < -0.4:

        return 3

    return 0

# =====================================
# PUSH PULL
# =====================================

def push_pull(pair_key):

    history = pair_history[
        pair_key
    ]

    if len(history) < 8:

        return 0

    variation = (

        max(history)

        -

        min(history)

    )

    if variation > 100:

        return 2

    return 0

# =====================================
# CROWD DISTURBANCE
# =====================================

def crowd_disturbance(ids):

    chaos_count = 0

    for track_id in ids:

        if motion_chaos(
            track_id
        ) > 0:

            chaos_count += 1

    if chaos_count >= 3:

        return 5

    return 0

# =====================================
# MAIN
# =====================================

def detect_fight(tracked_people):

    global fight_frames

    score = 0

    centers = {}

    # -------------------------

    for track_id, center in tracked_people:

        update_track(
            track_id,
            center
        )

        centers[
            track_id
        ] = center

    ids = list(
        centers.keys()
    )

    # -------------------------
    # INDIVIDUAL FEATURES
    # -------------------------

    for track_id in ids:

        score += velocity_burst(
            track_id
        )

        score += motion_chaos(
            track_id
        )

    # -------------------------
    # PAIR FEATURES
    # -------------------------

    for i in range(len(ids)):

        for j in range(
            i + 1,
            len(ids)
        ):

            id1 = ids[i]
            id2 = ids[j]

            dist = distance(

                centers[id1],

                centers[id2]

            )

            pair_key = tuple(
                sorted(
                    [id1, id2]
                )
            )

            pair_history[
                pair_key
            ].append(dist)

            # Distance

            if dist < 120:

                score += 1

            # Push Pull

            score += push_pull(
                pair_key
            )

            # Direction Conflict

            score += direction_conflict(
                id1,
                id2
            )

    # -------------------------
    # Crowd Disturbance
    # -------------------------

    score += crowd_disturbance(
        ids
    )

    # -------------------------
    # Temporal Filter
    # -------------------------

    if score >= FIGHT_SCORE_THRESHOLD:

        fight_frames += 1

    else:

        fight_frames = max(
            0,
            fight_frames - 0.5
        )

    # -------------------------
    # Decision
    # -------------------------

    if fight_frames >= FIGHT_CONFIRM_FRAMES:

        return (
            "FIGHT DETECTED",
            score
        )

    return (
        "NORMAL",
        score
    )