
import cv2
import time
import math

from src.hand_tracking import HandTracker
from src.gestures import GestureDetector
from src.canvas import AirCanvas
from src.toolbar import Toolbar


# =====================================
# INITIALISE
# =====================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

tracker = HandTracker(max_hands=2)
gesture_detector = GestureDetector()
canvas = AirCanvas()
toolbar = Toolbar()


# =====================================
# RECTANGLE CREATION
# =====================================

rectangle_active = False

rectangle_point1 = None
rectangle_point2 = None

rectangle_colour = (255, 0, 0)

rectangle_last_midpoint = None
rectangle_last_distance = None

# Minimum distance change needed to recognise resizing.
RESIZE_THRESHOLD = 12


# =====================================
# TRASH BIN
# =====================================

TRASH_WIDTH = 78
TRASH_HEIGHT = 70

trash_active = False


def get_trash_bounds(frame):

    height, width, _ = frame.shape

    centre_y = height // 2

    x1 = 15
    y1 = centre_y - TRASH_HEIGHT // 2

    x2 = x1 + TRASH_WIDTH
    y2 = y1 + TRASH_HEIGHT

    return x1, y1, x2, y2


def draw_trash_bin(frame, active=False):

    x1, y1, x2, y2 = get_trash_bounds(frame)

    colour = (0, 0, 255) if active else (180, 180, 180)

    # Subtle background behind the smaller bin icon.
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (35, 35, 35), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # Draw the bin using proportions so it scales with the hitbox.
    bin_width = x2 - x1
    bin_height = y2 - y1

    left = x1 + int(bin_width * 0.27)
    right = x2 - int(bin_width * 0.27)
    top = y1 + int(bin_height * 0.30)
    bottom = y2 - int(bin_height * 0.14)

    cv2.line(frame, (left - 4, top - 7), (right + 4, top - 7), colour, 3)
    cv2.line(
        frame,
        (x1 + int(bin_width * 0.43), top - 12),
        (x2 - int(bin_width * 0.43), top - 12),
        colour,
        3
    )
    cv2.line(frame, (left, top), (left + 4, bottom), colour, 3)
    cv2.line(frame, (right, top), (right - 4, bottom), colour, 3)
    cv2.line(frame, (left + 4, bottom), (right - 4, bottom), colour, 3)

    for fraction in (0.42, 0.58):
        line_x = x1 + int(bin_width * fraction)
        cv2.line(
            frame,
            (line_x, top + 5),
            (line_x, bottom - 4),
            colour,
            2
        )

    label = "DELETE" if active else "TRASH"
    cv2.putText(
        frame,
        label,
        (x1 + 8, y2 + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        colour,
        1
    )


def is_inside_trash(point, frame):

    if point is None:
        return False

    x1, y1, x2, y2 = get_trash_bounds(frame)

    px, py = point

    return (
        x1 <= px <= x2
        and y1 <= py <= y2
    )


# =====================================
# SINGLE-HAND SELECTION / EDITING
# =====================================

selection_mode = False

hovered_rectangle = None
hovered_handle = None

editing_rectangle = None
editing_handle = None

resize_offset_x = 0
resize_offset_y = 0

previous_pinch = False


# =====================================
# TWO-HAND MANIPULATION
# =====================================

two_hand_active = False
two_hand_rectangle = None


# =====================================
# CLEAR PROGRESS
# =====================================

clear_start = None
clear_duration = 1.5
clear_triggered = False


# =====================================
# INTERFACE
# =====================================

def draw_interface(frame, mode):

    height, width, _ = frame.shape

    cv2.putText(
        frame,
        f"MODE: {mode}",
        (20, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"COLOUR: {toolbar.current_colour}",
        (20, 150),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "S - SAVE     C - CLEAR     Q - QUIT",
        (20, height - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


def draw_clear_progress(frame, progress):

    height, width, _ = frame.shape

    bar_width = 350
    bar_height = 25

    x1 = (width - bar_width) // 2
    y1 = height - 80

    x2 = x1 + bar_width
    y2 = y1 + bar_height

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (255, 255, 255),
        2
    )

    filled_width = int(bar_width * progress)

    cv2.rectangle(
        frame,
        (x1, y1),
        (x1 + filled_width, y2),
        (0, 255, 0),
        -1
    )

    cv2.putText(
        frame,
        "CLEARING CANVAS...",
        (x1, y1 - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


# =====================================
# RECTANGLE COLOUR
# =====================================

def get_rectangle_colour():

    colour = toolbar.colours.get(
        toolbar.current_colour,
        (255, 255, 255)
    )

    if colour == "Eraser":
        return (255, 255, 255)

    return colour


# =====================================
# PINCH POSITION
# =====================================

def get_pinch_position(landmarks):

    if landmarks is None:
        return None

    thumb_x, thumb_y = landmarks[4]
    index_x, index_y = landmarks[8]

    return (
        int((thumb_x + index_x) / 2),
        int((thumb_y + index_y) / 2)
    )


def get_pinch_distance(landmarks):

    if landmarks is None:
        return None

    thumb = landmarks[4]
    index = landmarks[8]

    return math.hypot(
        index[0] - thumb[0],
        index[1] - thumb[1]
    )


def move_preview_rectangle(dx, dy):

    global rectangle_point1
    global rectangle_point2

    if rectangle_point1 is None or rectangle_point2 is None:
        return

    rectangle_point1 = (
        int(rectangle_point1[0] + dx),
        int(rectangle_point1[1] + dy)
    )

    rectangle_point2 = (
        int(rectangle_point2[0] + dx),
        int(rectangle_point2[1] + dy)
    )


def get_preview_centre():

    if rectangle_point1 is None or rectangle_point2 is None:
        return None

    return (
        (rectangle_point1[0] + rectangle_point2[0]) // 2,
        (rectangle_point1[1] + rectangle_point2[1]) // 2
    )


def reset_rectangle_preview():

    global rectangle_active
    global rectangle_point1
    global rectangle_point2
    global rectangle_last_midpoint
    global rectangle_last_distance

    rectangle_active = False

    rectangle_point1 = None
    rectangle_point2 = None

    rectangle_last_midpoint = None
    rectangle_last_distance = None


# =====================================
# MAIN LOOP
# =====================================

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    frame, landmarks, handedness = tracker.find_hands(frame)

    detected_hands = tracker.all_hands

    fingers = gesture_detector.get_finger_states(
        landmarks
    )

    gesture = gesture_detector.detect(fingers)

    fingertip = None

    if landmarks is not None:
        fingertip = landmarks[8]

    pinch_now = (
        fingers is not None
        and fingers["pinch"]
    )

    pinch_started = (
        pinch_now
        and not previous_pinch
    )

    pinch_position = get_pinch_position(landmarks)

    current_mode = gesture

    preview_rectangle = None
    selected_rectangle = None
    highlighted_handle = None

    trash_active = False

    # =================================
    # GET TWO-HAND PINCH INFORMATION
    # =================================

    hand_pinches = []

    for hand in detected_hands:

        hand_landmarks = hand["landmarks"]

        hand_fingers = gesture_detector.get_finger_states(
            hand_landmarks
        )

        hand_pinch = (
            hand_fingers is not None
            and hand_fingers["pinch"]
        )

        hand_position = get_pinch_position(
            hand_landmarks
        )

        hand_pinches.append({
            "pinch": hand_pinch,
            "position": hand_position
        })

    both_hands_detected = len(hand_pinches) >= 2

    both_pinching = (
        both_hands_detected
        and hand_pinches[0]["pinch"]
        and hand_pinches[1]["pinch"]
    )

    # =================================
    # TWO-HAND MANIPULATION
    # =================================

    two_hand_started = (
        both_pinching
        and not two_hand_active
    )

    if two_hand_started:

        hand1 = hand_pinches[0]["position"]
        hand2 = hand_pinches[1]["position"]

        midpoint = (
            (hand1[0] + hand2[0]) // 2,
            (hand1[1] + hand2[1]) // 2
        )

        rectangle_index = canvas.find_rectangle_at(
            midpoint
        )

        if rectangle_index is not None:

            canvas.stop_drawing()

            canvas.end_two_hand_transform()

            canvas.begin_two_hand_transform(
                rectangle_index,
                hand1,
                hand2
            )

            two_hand_active = True
            two_hand_rectangle = rectangle_index

            print(
                f"Two-hand manipulation started: "
                f"rectangle {rectangle_index}"
            )

    if two_hand_active:

        canvas.stop_drawing()

        if both_pinching:

            hand1 = hand_pinches[0]["position"]
            hand2 = hand_pinches[1]["position"]

            canvas.update_two_hand_transform(
                hand1,
                hand2
            )

            selected_rectangle = two_hand_rectangle

            current_mode = "Two-Hand Manipulation"

        else:

            canvas.end_two_hand_transform()

            two_hand_active = False
            two_hand_rectangle = None

            current_mode = "Manipulation Finished"

            print("Two-hand manipulation finished!")

    # =================================
    # NORMAL SINGLE-HAND CONTROLS
    # =================================

    if not two_hand_active:

        if gesture == "Selection Mode":

            selection_mode = True

        elif (
            not pinch_now
            and editing_rectangle is None
        ):

            selection_mode = False

        # =================================
        # CLEAR CANVAS GESTURE
        # =================================

        if gesture == "Clear Canvas":

            canvas.stop_drawing()

            reset_rectangle_preview()

            selection_mode = False

            hovered_rectangle = None
            hovered_handle = None

            editing_rectangle = None
            editing_handle = None

            if clear_start is None:
                clear_start = time.time()

            elapsed = time.time() - clear_start

            progress = min(
                elapsed / clear_duration,
                1.0
            )

            if (
                elapsed >= clear_duration
                and not clear_triggered
            ):

                canvas.clear()

                clear_triggered = True

                print("Canvas cleared!")

            draw_clear_progress(
                frame,
                progress
            )

            current_mode = "Clear Canvas"

        else:

            clear_start = None
            clear_triggered = False

            # =================================
            # RESIZE EXISTING RECTANGLE
            # =================================

            if editing_rectangle is not None:

                canvas.stop_drawing()

                selected_rectangle = editing_rectangle
                highlighted_handle = editing_handle

                if pinch_now and pinch_position is not None:

                    target_x = (
                        pinch_position[0] - resize_offset_x
                    )

                    target_y = (
                        pinch_position[1] - resize_offset_y
                    )

                    canvas.resize_rectangle(
                        editing_rectangle,
                        editing_handle,
                        (target_x, target_y)
                    )

                    current_mode = "Resizing Rectangle"

                else:

                    print("Rectangle resized!")

                    editing_rectangle = None
                    editing_handle = None

                    current_mode = "Selection Mode"

            # =================================
            # CREATE RECTANGLE
            # =================================

            elif rectangle_active:

                canvas.stop_drawing()

                if gesture == "Confirm Rectangle":

                    if (
                        rectangle_point1 is not None
                        and rectangle_point2 is not None
                    ):

                        canvas.add_rectangle(
                            rectangle_point1,
                            rectangle_point2,
                            rectangle_colour
                        )

                        print("Rectangle permanently saved!")

                    reset_rectangle_preview()

                    current_mode = "Rectangle Saved"

                elif landmarks is not None:

                    # Keep tracking the thumb and index fingertips while
                    # the preview is active, even when they are no longer
                    # close enough to count as a pinch. This lets the user
                    # spread their fingers to enlarge the rectangle or bring
                    # them together to make it smaller.
                    rectangle_point1 = landmarks[4]
                    rectangle_point2 = landmarks[8]

                    rectangle_last_midpoint = get_pinch_position(landmarks)
                    rectangle_last_distance = get_pinch_distance(landmarks)

                    # Check whether the preview has reached the bin.
                    preview_centre = get_preview_centre()

                    if is_inside_trash(preview_centre, frame):

                        trash_active = True
                        reset_rectangle_preview()

                        current_mode = "Rectangle Deleted"
                        print("Temporary rectangle deleted!")

                    else:

                        preview_rectangle = (
                            rectangle_point1,
                            rectangle_point2,
                            rectangle_colour
                        )

                        current_mode = "Rectangle Preview"

                else:

                    # Keep the last preview visible if the hand briefly
                    # leaves the camera frame.
                    preview_rectangle = (
                        rectangle_point1,
                        rectangle_point2,
                        rectangle_colour
                    )

                    current_mode = "Rectangle Preview"

            # =================================
            # SELECTION MODE
            # =================================

            elif selection_mode:

                canvas.stop_drawing()

                handle_match = canvas.find_rectangle_handle(
                    fingertip,
                    radius=45
                )

                hovered_rectangle = None
                hovered_handle = None

                if handle_match is not None:

                    hovered_rectangle, hovered_handle = handle_match

                    selected_rectangle = hovered_rectangle
                    highlighted_handle = hovered_handle

                else:

                    toolbar.update_selection(
                        fingertip
                    )

                if pinch_started:

                    if (
                        hovered_rectangle is not None
                        and hovered_handle is not None
                        and pinch_position is not None
                    ):

                        editing_rectangle = hovered_rectangle
                        editing_handle = hovered_handle

                        handles = canvas.get_rectangle_handles(
                            canvas.rectangles[editing_rectangle]
                        )

                        handle_x, handle_y = handles[editing_handle]

                        resize_offset_x = (
                            pinch_position[0] - handle_x
                        )

                        resize_offset_y = (
                            pinch_position[1] - handle_y
                        )

                        selected_rectangle = editing_rectangle
                        highlighted_handle = editing_handle

                        current_mode = "Editing Rectangle"

                        print(
                            f"Editing rectangle {editing_rectangle}, "
                            f"handle: {editing_handle}"
                        )

                    else:

                        current_mode = "Select a Rectangle Handle"

                else:

                    current_mode = "Selection Mode"

            # =================================
            # START NEW RECTANGLE
            # =================================

            elif (
                pinch_started
                and landmarks is not None
            ):

                canvas.stop_drawing()

                rectangle_active = True

                rectangle_point1 = landmarks[4]
                rectangle_point2 = landmarks[8]

                rectangle_colour = get_rectangle_colour()

                rectangle_last_midpoint = get_pinch_position(
                    landmarks
                )

                rectangle_last_distance = get_pinch_distance(
                    landmarks
                )

                current_mode = "Creating Rectangle"

                print("New rectangle started!")

            # =================================
            # FREEHAND DRAWING
            # =================================

            elif gesture == "Drawing Mode":

                selected_colour = toolbar.colours.get(
                    toolbar.current_colour,
                    (255, 255, 255)
                )

                canvas.draw(
                    fingertip,
                    selected_colour
                )

                current_mode = "Drawing Mode"

            # =================================
            # PEN UP
            # =================================

            else:

                canvas.stop_drawing()

                current_mode = "Pen Up"

    else:

        selected_rectangle = two_hand_rectangle

    # =================================
    # UPDATE PINCH HISTORY
    # =================================

    previous_pinch = pinch_now

    # =================================
    # DISPLAY CANVAS
    # =================================

    frame = canvas.combine(
        frame,
        preview_rectangle,
        selected_rectangle,
        highlighted_handle
    )

    # =================================
    # TRASH BIN
    # =================================

    draw_trash_bin(
        frame,
        trash_active
    )

    # =================================
    # TOOLBAR
    # =================================

    if (
        selection_mode
        and editing_rectangle is None
        and not two_hand_active
    ):

        toolbar.draw(frame)

    # =================================
    # INTERFACE
    # =================================

    draw_interface(
        frame,
        current_mode
    )

    # =================================
    # DISPLAY
    # =================================

    cv2.imshow(
        "Air Canvas",
        frame
    )

    # =================================
    # KEYBOARD
    # =================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):

        break

    elif key == ord("c"):

        canvas.clear()

        reset_rectangle_preview()

        selection_mode = False

        hovered_rectangle = None
        hovered_handle = None

        editing_rectangle = None
        editing_handle = None

        two_hand_active = False
        two_hand_rectangle = None

        previous_pinch = False

        print("Canvas cleared!")

    elif key == ord("s"):

        filename = canvas.save()

        print(
            f"Drawing saved: {filename}"
        )


# =====================================
# CLOSE APPLICATION
# =====================================

cap.release()

tracker.close()

cv2.destroyAllWindows()
