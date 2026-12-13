import cv2
import numpy as np
import os
import math
from datetime import datetime


class AirCanvas:

    def __init__(self, width=1280, height=720):

        self.width = width
        self.height = height

        self.canvas = np.zeros(
            (height, width, 3),
            dtype=np.uint8
        )

        self.previous_point = None
        self.smooth_point = None

        self.brush_size = 6
        self.eraser_size = 45

        self.rectangles = []

        # Two-hand transformation state.
        self.transform_rectangle = None
        self.transform_start = None

    # =====================================
    # FREEHAND DRAWING
    # =====================================

    def draw(self, point, colour):

        if point is None:
            self.stop_drawing()
            return

        x, y = point

        if self.smooth_point is None:
            self.smooth_point = (x, y)

        else:
            old_x, old_y = self.smooth_point

            movement = math.hypot(
                x - old_x,
                y - old_y
            )

            # Adaptive smoothing:
            # small movements are filtered more strongly,
            # while larger movements remain responsive.
            if movement < 4:
                alpha = 0.35
            elif movement < 15:
                alpha = 0.65
            else:
                alpha = 0.90

            new_x = int(
                old_x * (1 - alpha) + x * alpha
            )

            new_y = int(
                old_y * (1 - alpha) + y * alpha
            )

            self.smooth_point = (new_x, new_y)

        current_point = self.smooth_point

        if colour == "Eraser":
            thickness = self.eraser_size
            draw_colour = (0, 0, 0)
        else:
            thickness = self.brush_size
            draw_colour = colour

        if self.previous_point is not None:
            cv2.line(
                self.canvas,
                self.previous_point,
                current_point,
                draw_colour,
                thickness,
                cv2.LINE_AA
            )

        self.previous_point = current_point

    def stop_drawing(self):

        self.previous_point = None
        self.smooth_point = None

    # =====================================
    # RECTANGLE STORAGE
    # =====================================

    def add_rectangle(self, point1, point2, colour):

        x1, y1 = point1
        x2, y2 = point2

        x1, x2 = sorted((int(x1), int(x2)))
        y1, y2 = sorted((int(y1), int(y2)))

        rectangle = {
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "colour": colour,
            "angle": 0.0
        }

        self.rectangles.append(rectangle)

        return len(self.rectangles) - 1

    def draw_rectangle(self, point1, point2, colour):

        return self.add_rectangle(
            point1,
            point2,
            colour
        )

    # =====================================
    # RECTANGLE GEOMETRY
    # =====================================

    def get_rectangle_centre(self, rectangle):

        return (
            (rectangle["x1"] + rectangle["x2"]) / 2,
            (rectangle["y1"] + rectangle["y2"]) / 2
        )

    def get_rectangle_corners(self, rectangle):

        x1 = rectangle["x1"]
        y1 = rectangle["y1"]
        x2 = rectangle["x2"]
        y2 = rectangle["y2"]

        cx, cy = self.get_rectangle_centre(rectangle)

        angle = math.radians(
            rectangle.get("angle", 0.0)
        )

        corners = [
            (x1, y1),
            (x2, y1),
            (x2, y2),
            (x1, y2)
        ]

        rotated = []

        for x, y in corners:

            dx = x - cx
            dy = y - cy

            rx = (
                dx * math.cos(angle)
                - dy * math.sin(angle)
            )

            ry = (
                dx * math.sin(angle)
                + dy * math.cos(angle)
            )

            rotated.append((
                int(cx + rx),
                int(cy + ry)
            ))

        return rotated

    def point_inside_rectangle(self, point, rectangle):

        if point is None:
            return False

        px, py = point

        cx, cy = self.get_rectangle_centre(rectangle)

        angle = math.radians(
            -rectangle.get("angle", 0.0)
        )

        dx = px - cx
        dy = py - cy

        local_x = (
            dx * math.cos(angle)
            - dy * math.sin(angle)
        )

        local_y = (
            dx * math.sin(angle)
            + dy * math.cos(angle)
        )

        width = rectangle["x2"] - rectangle["x1"]
        height = rectangle["y2"] - rectangle["y1"]

        return (
            abs(local_x) <= width / 2
            and abs(local_y) <= height / 2
        )

    def find_rectangle_at(self, point):

        if point is None:
            return None

        for index in reversed(range(len(self.rectangles))):

            if self.point_inside_rectangle(
                point,
                self.rectangles[index]
            ):
                return index

        return None

    # =====================================
    # TWO-HAND TRANSFORMATION
    # =====================================

    def begin_two_hand_transform(
        self,
        rectangle_index,
        hand1,
        hand2
    ):

        if not 0 <= rectangle_index < len(self.rectangles):
            return False

        rectangle = self.rectangles[rectangle_index]

        self.transform_rectangle = rectangle_index

        self.transform_start = {
            "rectangle": rectangle.copy(),
            "hand1": hand1,
            "hand2": hand2
        }

        return True

    def update_two_hand_transform(self, hand1, hand2):

        if self.transform_start is None:
            return

        index = self.transform_rectangle

        if index is None or index >= len(self.rectangles):
            return

        start = self.transform_start

        original = start["rectangle"]

        start1 = start["hand1"]
        start2 = start["hand2"]

        # Initial and current hand midpoints.
        start_mid = (
            (start1[0] + start2[0]) / 2,
            (start1[1] + start2[1]) / 2
        )

        current_mid = (
            (hand1[0] + hand2[0]) / 2,
            (hand1[1] + hand2[1]) / 2
        )

        # Initial and current distances.
        start_distance = math.hypot(
            start2[0] - start1[0],
            start2[1] - start1[1]
        )

        current_distance = math.hypot(
            hand2[0] - hand1[0],
            hand2[1] - hand1[1]
        )

        if start_distance < 10:
            return

        scale = current_distance / start_distance
        scale = max(0.2, min(scale, 4.0))

        # Calculate rotation.
        start_angle = math.atan2(
            start2[1] - start1[1],
            start2[0] - start1[0]
        )

        current_angle = math.atan2(
            hand2[1] - hand1[1],
            hand2[0] - hand1[0]
        )

        angle_change = math.degrees(
            current_angle - start_angle
        )

        original_cx, original_cy = (
            (original["x1"] + original["x2"]) / 2,
            (original["y1"] + original["y2"]) / 2
        )

        original_width = original["x2"] - original["x1"]
        original_height = original["y2"] - original["y1"]

        new_width = max(10, original_width * scale)
        new_height = max(10, original_height * scale)

        new_cx = (
            original_cx
            + current_mid[0]
            - start_mid[0]
        )

        new_cy = (
            original_cy
            + current_mid[1]
            - start_mid[1]
        )

        rectangle = self.rectangles[index]

        rectangle["x1"] = int(new_cx - new_width / 2)
        rectangle["x2"] = int(new_cx + new_width / 2)

        rectangle["y1"] = int(new_cy - new_height / 2)
        rectangle["y2"] = int(new_cy + new_height / 2)

        rectangle["angle"] = (
            original.get("angle", 0.0)
            + angle_change
        )

        # Keep the object within reasonable canvas bounds.
        rectangle["x1"] = max(-self.width, rectangle["x1"])
        rectangle["x2"] = min(self.width * 2, rectangle["x2"])

        rectangle["y1"] = max(-self.height, rectangle["y1"])
        rectangle["y2"] = min(self.height * 2, rectangle["y2"])

    def end_two_hand_transform(self):

        self.transform_rectangle = None
        self.transform_start = None

    # =====================================
    # RECTANGLE HANDLES
    # =====================================

    def get_rectangle_handles(self, rectangle):

        corners = self.get_rectangle_corners(rectangle)

        tl, tr, br, bl = corners

        def midpoint(a, b):

            return (
                (a[0] + b[0]) // 2,
                (a[1] + b[1]) // 2
            )

        return {
            "tl": tl,
            "tr": tr,
            "br": br,
            "bl": bl,
            "top": midpoint(tl, tr),
            "right": midpoint(tr, br),
            "bottom": midpoint(bl, br),
            "left": midpoint(tl, bl)
        }

    def find_rectangle_handle(self, point, radius=40):

        if point is None:
            return None

        px, py = point

        closest_match = None
        closest_distance = radius

        for rectangle_index in reversed(
            range(len(self.rectangles))
        ):

            rectangle = self.rectangles[rectangle_index]
            handles = self.get_rectangle_handles(rectangle)

            for handle_name, handle_point in handles.items():

                hx, hy = handle_point

                distance = np.hypot(
                    px - hx,
                    py - hy
                )

                if distance < closest_distance:

                    closest_distance = distance

                    closest_match = (
                        rectangle_index,
                        handle_name
                    )

        return closest_match

    # =====================================
    # SINGLE-HAND RECTANGLE RESIZING
    # =====================================

    def resize_rectangle(self, rectangle_index, handle, point):

        if point is None:
            return

        if not 0 <= rectangle_index < len(self.rectangles):
            return

        x, y = point

        x = int(np.clip(x, 1, self.width - 2))
        y = int(np.clip(y, 1, self.height - 2))

        rectangle = self.rectangles[rectangle_index]

        x1 = rectangle["x1"]
        y1 = rectangle["y1"]
        x2 = rectangle["x2"]
        y2 = rectangle["y2"]

        if handle == "tl":

            rectangle["x1"] = min(x, x2 - 1)
            rectangle["y1"] = min(y, y2 - 1)

        elif handle == "tr":

            rectangle["x2"] = max(x, x1 + 1)
            rectangle["y1"] = min(y, y2 - 1)

        elif handle == "bl":

            rectangle["x1"] = min(x, x2 - 1)
            rectangle["y2"] = max(y, y1 + 1)

        elif handle == "br":

            rectangle["x2"] = max(x, x1 + 1)
            rectangle["y2"] = max(y, y1 + 1)

        elif handle == "left":

            rectangle["x1"] = min(x, x2 - 1)

        elif handle == "right":

            rectangle["x2"] = max(x, x1 + 1)

        elif handle == "top":

            rectangle["y1"] = min(y, y2 - 1)

        elif handle == "bottom":

            rectangle["y2"] = max(y, y1 + 1)

    # =====================================
    # DRAW RECTANGLES
    # =====================================

    def render_rectangles(self, display_canvas):

        for rectangle in self.rectangles:

            corners = self.get_rectangle_corners(rectangle)

            points = np.array(
                corners,
                dtype=np.int32
            )

            cv2.polylines(
                display_canvas,
                [points],
                True,
                rectangle["colour"],
                3,
                cv2.LINE_AA
            )

    def draw_rectangle_handles(
        self,
        display_canvas,
        rectangle_index,
        highlighted_handle=None
    ):

        if rectangle_index is None:
            return

        if not 0 <= rectangle_index < len(self.rectangles):
            return

        rectangle = self.rectangles[rectangle_index]
        handles = self.get_rectangle_handles(rectangle)

        for name, point in handles.items():

            x, y = point

            if name == highlighted_handle:
                handle_colour = (0, 255, 0)
                radius = 10
            else:
                handle_colour = (255, 255, 255)
                radius = 7

            cv2.circle(
                display_canvas,
                (x, y),
                radius,
                handle_colour,
                -1,
                cv2.LINE_AA
            )

            cv2.circle(
                display_canvas,
                (x, y),
                radius,
                (0, 0, 0),
                2,
                cv2.LINE_AA
            )

    # =====================================
    # CLEAR CANVAS
    # =====================================

    def clear(self):

        self.canvas = np.zeros(
            (self.height, self.width, 3),
            dtype=np.uint8
        )

        self.rectangles.clear()

        self.stop_drawing()
        self.end_two_hand_transform()

    # =====================================
    # FINAL IMAGE
    # =====================================

    def get_final_canvas(self):

        final_canvas = self.canvas.copy()

        self.render_rectangles(final_canvas)

        return final_canvas

    # =====================================
    # SAVE
    # =====================================

    def save(self):

        os.makedirs("drawings", exist_ok=True)

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )

        filename = f"drawings/aircanvas_{timestamp}.png"

        cv2.imwrite(
            filename,
            self.get_final_canvas()
        )

        return filename

    # =====================================
    # COMBINE WITH WEBCAM
    # =====================================

    def combine(
        self,
        frame,
        preview_rectangle=None,
        selected_rectangle=None,
        highlighted_handle=None
    ):

        display_canvas = self.canvas.copy()

        self.render_rectangles(display_canvas)

        if preview_rectangle is not None:

            point1, point2, colour = preview_rectangle

            cv2.rectangle(
                display_canvas,
                point1,
                point2,
                colour,
                3,
                cv2.LINE_AA
            )

        self.draw_rectangle_handles(
            display_canvas,
            selected_rectangle,
            highlighted_handle
        )

        gray = cv2.cvtColor(
            display_canvas,
            cv2.COLOR_BGR2GRAY
        )

        _, mask = cv2.threshold(
            gray,
            10,
            255,
            cv2.THRESH_BINARY
        )

        inverse_mask = cv2.bitwise_not(mask)

        background = cv2.bitwise_and(
            frame,
            frame,
            mask=inverse_mask
        )

        foreground = cv2.bitwise_and(
            display_canvas,
            display_canvas,
            mask=mask
        )

        return cv2.add(
            background,
            foreground
        )
