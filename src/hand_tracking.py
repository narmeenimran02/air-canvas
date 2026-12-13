
import cv2
import mediapipe as mp
import math


class HandTracker:

    def __init__(
        self,
        max_hands=2,
        detection_confidence=0.7,
        tracking_confidence=0.7
    ):

        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )

        self.all_hands = []
        self.smoothed_landmarks = {}

    def smooth_landmarks(self, landmarks, hand_id):

        previous = self.smoothed_landmarks.get(hand_id)

        if previous is None:
            self.smoothed_landmarks[hand_id] = landmarks
            return landmarks

        smoothed = []

        for old_point, new_point in zip(previous, landmarks):

            movement = math.hypot(
                new_point[0] - old_point[0],
                new_point[1] - old_point[1]
            )

            # Adaptive responsiveness.
            if movement < 4:
                alpha = 0.35
            elif movement < 15:
                alpha = 0.60
            else:
                alpha = 0.85

            x = int(
                old_point[0] * (1 - alpha)
                + new_point[0] * alpha
            )

            y = int(
                old_point[1] * (1 - alpha)
                + new_point[1] * alpha
            )

            smoothed.append((x, y))

        self.smoothed_landmarks[hand_id] = smoothed

        return smoothed

    def find_hands(self, frame):

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = self.hands.process(rgb_frame)

        self.all_hands = []

        height, width, _ = frame.shape

        if results.multi_hand_landmarks:

            for index, hand_landmarks in enumerate(
                results.multi_hand_landmarks
            ):

                self.mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS
                )

                raw_landmarks = []

                for landmark in hand_landmarks.landmark:

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    raw_landmarks.append((x, y))

                handedness = None

                if (
                    results.multi_handedness
                    and index < len(results.multi_handedness)
                ):

                    handedness = (
                        results.multi_handedness[index]
                        .classification[0].label
                    )

                hand_id = handedness if handedness else index

                landmarks = self.smooth_landmarks(
                    raw_landmarks,
                    hand_id
                )

                self.all_hands.append({
                    "landmarks": landmarks,
                    "handedness": handedness
                })

        else:
            # Reset tracking history when no hands are visible.
            self.smoothed_landmarks.clear()

        if self.all_hands:

            landmarks = self.all_hands[0]["landmarks"]
            handedness = self.all_hands[0]["handedness"]

        else:

            landmarks = None
            handedness = None

        return frame, landmarks, handedness

    def close(self):

        self.hands.close()
