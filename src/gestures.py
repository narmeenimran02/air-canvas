import math


class GestureDetector:

    def get_finger_states(self, landmarks):

        if landmarks is None:
            return None

        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]

        thumb = abs(
            thumb_tip[0] - thumb_ip[0]
        ) > 25

        index = (
            landmarks[8][1] <
            landmarks[6][1] - 10
        )

        middle = (
            landmarks[12][1] <
            landmarks[10][1] - 10
        )

        ring = (
            landmarks[16][1] <
            landmarks[14][1] - 10
        )

        # Orientation-tolerant pinky detection.
        wrist = landmarks[0]
        pinky_tip = landmarks[20]
        pinky_pip = landmarks[18]

        tip_distance = math.hypot(
            pinky_tip[0] - wrist[0],
            pinky_tip[1] - wrist[1]
        )

        pip_distance = math.hypot(
            pinky_pip[0] - wrist[0],
            pinky_pip[1] - wrist[1]
        )

        pinky = tip_distance > pip_distance * 1.12

        # Thumb-index pinch detection.
        distance = math.hypot(
            thumb_tip[0] - landmarks[8][0],
            thumb_tip[1] - landmarks[8][1]
        )

        palm_width = math.hypot(
            landmarks[5][0] - landmarks[17][0],
            landmarks[5][1] - landmarks[17][1]
        )

        pinch_threshold = max(
            22,
            palm_width * 0.32
        )

        pinch = distance < pinch_threshold

        thumb_up = self.is_thumbs_up(landmarks)

        return {
            "thumb": thumb,
            "thumb_up": thumb_up,
            "index": index,
            "middle": middle,
            "ring": ring,
            "pinky": pinky,
            "pinch": pinch
        }


    def is_thumbs_up(self, landmarks):
        """Recognise an upright thumb while the other four fingers are curled."""
        if landmarks is None:
            return False

        wrist_y = landmarks[0][1]
        thumb_tip_y = landmarks[4][1]
        thumb_ip_y = landmarks[3][1]

        other_fingers_curled = all(
            landmarks[tip][1] >= landmarks[pip][1] - 5
            for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))
        )

        thumb_points_up = (
            thumb_tip_y < thumb_ip_y - 12
            and thumb_tip_y < wrist_y - 35
        )

        return thumb_points_up and other_fingers_curled

    def detect(self, fingers):

        if fingers is None:
            return "No Hand"

        # Full open palm clears the canvas.
        if all([
            fingers["thumb"],
            fingers["index"],
            fingers["middle"],
            fingers["ring"],
            fingers["pinky"]
        ]):
            return "Clear Canvas"

        if fingers.get("thumb_up", False):
            return "Thumbs Up"

        # Pinky raised confirms a rectangle.
        if (
            fingers["pinky"]
            and not fingers["middle"]
            and not fingers["ring"]
        ):
            return "Confirm Rectangle"

        # Pinch is handled separately by main.py.
        if fingers["pinch"]:
            return "Pinch Start"

        # Index and middle fingers enter Selection Mode.
        if (
            fingers["index"]
            and fingers["middle"]
            and not fingers["ring"]
            and not fingers["pinky"]
        ):
            return "Selection Mode"

        # Index finger draws freely.
        if (
            fingers["index"]
            and not fingers["middle"]
            and not fingers["ring"]
            and not fingers["pinky"]
        ):
            return "Drawing Mode"

        return "Pen Up"
