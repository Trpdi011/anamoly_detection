import math

previous_angle = None

fall_counter = 0

FALL_DISPLAY_FRAMES = 30

FALL_ANGLE_THRESHOLD_LOW = 40

FALL_ANGLE_THRESHOLD_HIGH = 140

ANGLE_CHANGE_THRESHOLD = 50


def calculate_body_angle(person_keypoints):

    left_shoulder = person_keypoints[5]
    right_shoulder = person_keypoints[6]

    left_hip = person_keypoints[11]
    right_hip = person_keypoints[12]

    shoulder_x = (
        left_shoulder[0] +
        right_shoulder[0]
    ) / 2

    shoulder_y = (
        left_shoulder[1] +
        right_shoulder[1]
    ) / 2

    hip_x = (
        left_hip[0] +
        right_hip[0]
    ) / 2

    hip_y = (
        left_hip[1] +
        right_hip[1]
    ) / 2

    dx = hip_x - shoulder_x
    dy = hip_y - shoulder_y

    angle = abs(
        math.degrees(
            math.atan2(dy, dx)
        )
    )

    return angle


def detect_fall(person_keypoints):

    global previous_angle
    global fall_counter

    try:

        angle = calculate_body_angle(
            person_keypoints
        )

        # Keep alert active

        if fall_counter > 0:

            fall_counter -= 1

            previous_angle = angle

            return (
                "FALL DETECTED",
                angle
            )

        # First frame

        if previous_angle is None:

            previous_angle = angle

            return (
                "NORMAL",
                angle
            )

        angle_change = abs(
            angle - previous_angle
        )

        previous_angle = angle

        # FALL

        if (

            angle_change >
            ANGLE_CHANGE_THRESHOLD

            and

            (
                angle <
                FALL_ANGLE_THRESHOLD_LOW

                or

                angle >
                FALL_ANGLE_THRESHOLD_HIGH
            )

        ):

            fall_counter = (
                FALL_DISPLAY_FRAMES
            )

            return (
                "FALL DETECTED",
                angle
            )

        # LYING

        if (

            angle <
            FALL_ANGLE_THRESHOLD_LOW

            or

            angle >
            FALL_ANGLE_THRESHOLD_HIGH

        ):

            return (
                "LYING",
                angle
            )

        return (
            "NORMAL",
            angle
        )

    except:

        return (
            "NORMAL",
            0
        )