import math
from collections import defaultdict, deque

# =====================================
# Histories
# =====================================

track_history = defaultdict(
    lambda: deque(maxlen=30)
)

speed_history = defaultdict(
    lambda: deque(maxlen=30)
)

pair_distance_history = defaultdict(
    lambda: deque(maxlen=30)
)

fight_frames = 0

# =====================================
# Distance
# =====================================

def distance(p1, p2):

    return math.sqrt(

        (p1[0] - p2[0]) ** 2 +

        (p1[1] - p2[1]) ** 2

    )

# =====================================
# Update Track
# =====================================

def update_track(track_id, center):

    track_history[
        track_id
    ].append(center)

# =====================================
# Speed
# =====================================

def calculate_speed(track_id):

    history = track_history[
        track_id
    ]

    if len(history) < 2:

        return 0

    return distance(

        history[-1],
        history[-2]

    )

# =====================================
# Acceleration
# =====================================

def calculate_acceleration(
    track_id
):

    speed = calculate_speed(
        track_id
    )

    speed_history[
        track_id
    ].append(speed)

    if len(
        speed_history[
            track_id
        ]
    ) < 2:

        return 0

    return (

        speed_history[
            track_id
        ][-1]

        -

        speed_history[
            track_id
        ][-2]

    )

# =====================================
# Direction Change
# =====================================

def direction_change_score(
    track_id
):

    history = track_history[
        track_id
    ]

    if len(history) < 4:

        return 0

    x1, y1 = history[-4]
    x2, y2 = history[-3]
    x3, y3 = history[-2]
    x4, y4 = history[-1]

    vx1 = x2 - x1
    vy1 = y2 - y1

    vx2 = x4 - x3
    vy2 = y4 - y3

    dot = (

        vx1 * vx2 +

        vy1 * vy2

    )

    mag1 = math.sqrt(
        vx1**2 + vy1**2
    )

    mag2 = math.sqrt(
        vx2**2 + vy2**2
    )

    if mag1 == 0 or mag2 == 0:

        return 0

    cos_theta = dot / (
        mag1 * mag2
    )

    cos_theta = max(
        -1,
        min(1, cos_theta)
    )

    angle = math.degrees(
        math.acos(
            cos_theta
        )
    )

    if angle > 90:

        return 2

    return 0

# =====================================
# Pair Analysis
# =====================================

def pair_score(
    id1,
    center1,
    id2,
    center2
):

    score = 0

    dist = distance(
        center1,
        center2
    )

    pair_key = tuple(
        sorted(
            [id1, id2]
        )
    )

    pair_distance_history[
        pair_key
    ].append(dist)

    # Close Contact

    if dist < 120:

        score += 2

    # Push Pull

    history = pair_distance_history[
        pair_key
    ]

    if len(history) > 10:

        variation = (

            max(history)

            -

            min(history)

        )

        if variation > 80:

            score += 3

    return score

# =====================================
# Main Fight Logic
# =====================================

def detect_fight(
    tracked_people
):

    global fight_frames

    total_score = 0

    centers = {}

    # ------------------

    for track_id, center in tracked_people:

        update_track(
            track_id,
            center
        )

        centers[
            track_id
        ] = center

        speed = calculate_speed(
            track_id
        )

        accel = calculate_acceleration(
            track_id
        )

        if speed > 15:

            total_score += 1

        if accel > 8:

            total_score += 2

        if accel < -8:

            total_score += 2

        total_score += (
            direction_change_score(
                track_id
            )
        )

    # ------------------

    ids = list(
        centers.keys()
    )

    for i in range(
        len(ids)
    ):

        for j in range(
            i + 1,
            len(ids)
        ):

            total_score += pair_score(

                ids[i],

                centers[
                    ids[i]
                ],

                ids[j],

                centers[
                    ids[j]
                ]

            )

    # ------------------

    if total_score >= 8:

        fight_frames += 1

    else:

        fight_frames = max(
            0,
            fight_frames - 1
        )

    # Temporal Verification

    if fight_frames > 0:

        return (
            "FIGHT DETECTED",
            total_score
        )

    return (
        "NORMAL",
        total_score
    )