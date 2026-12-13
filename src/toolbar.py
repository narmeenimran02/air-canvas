import cv2
import time


class Toolbar:

    def __init__(self):

        self.colours = {
            "Blue": (255, 0, 0),
            "Green": (0, 255, 0),
            "Red": (0, 0, 255),
            "Yellow": (0, 255, 255),
            "Eraser": "Eraser"
        }

        self.current_colour = "Blue"

        self.buttons = [
            ("Blue", 20, 160),
            ("Green", 170, 310),
            ("Red", 320, 460),
            ("Yellow", 470, 630),
            ("Eraser", 640, 800)
        ]

        self.hover_start = None
        self.hover_delay = 0.35
        self.hovered_button = None

    def draw(self, frame):

        for name, x1, x2 in self.buttons:

            colour = self.colours[name]

            if name == "Eraser":
                display_colour = (120, 120, 120)
            else:
                display_colour = colour

            cv2.rectangle(
                frame,
                (x1, 15),
                (x2, 75),
                display_colour,
                -1
            )

            cv2.putText(
                frame,
                name,
                (x1 + 12, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            if name == self.current_colour:

                cv2.rectangle(
                    frame,
                    (x1, 15),
                    (x2, 75),
                    (255, 255, 255),
                    3
                )

        return frame

    def update_selection(self, point):

        if point is None:
            self.hover_start = None
            self.hovered_button = None
            return

        x, y = point

        selected = None

        for name, x1, x2 in self.buttons:

            if x1 <= x <= x2 and 15 <= y <= 75:
                selected = name
                break

        if selected is None:

            self.hover_start = None
            self.hovered_button = None
            return

        if selected != self.hovered_button:

            self.hovered_button = selected
            self.hover_start = time.time()

        elif time.time() - self.hover_start >= self.hover_delay:

            self.current_colour = selected
            self.hover_start = None
            self.hovered_button = None
