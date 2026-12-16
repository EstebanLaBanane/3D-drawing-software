"""Drawing menu (UI team): color buttons, Undo and Clear.

Buttons never touch the drawing storage. Each press enqueues an AppCommand on the
Coordinator, so the core stays the only owner of points, colors and history.

It subclasses the legacy `Menu` and keeps its calling convention
(`draw_interactibles(frame)` and `check_interactions(finger=..., frame=...)`),
so `detector.py` needs no new calls. It adds:
  * labels, readable on the mirrored output (the frame is flipped after the menu is drawn)
  * buttons that can be pressed again after the finger leaves them
  * tolerance for short tracking dropouts and jitter (smoothing, grace period)
  * a layout that follows the frame width (webcam or RGB-D camera)
"""
import time

import cv2
import numpy as np

from Hand import Finger
from Interactible import Interactible, Menu
from extensions.contracts import AppCommand, CommandKind, MAX_BRUSH_SIZE, MIN_BRUSH_SIZE

COLORS = {  # RGB, the order the core's SET_COLOR command uses
    'White': (255, 255, 255),
    'Red': (255, 0, 0),
    'Green': (0, 200, 0),
    'Blue': (0, 0, 255),
}
BUTTON_HEIGHT, MARGIN, MAX_BUTTON_WIDTH = 55, 10, 80
SIZE_STEP = 1  # Size - / Size + change the brush by this much


class CommandMenu(Menu):
    def __init__(self, app, interactibles, rgb_by_name, grace_time=0.5, hover_margin=4, smoothing=0.4):
        super().__init__(interactibles=interactibles)
        self.app = app
        self.rgb_by_name = rgb_by_name
        self.grace_time = grace_time      # Seconds the pointer may vanish before a hold is cancelled
        self.hover_margin = hover_margin  # Extra pixels around a button that is already being hovered
        self.smoothing = smoothing        # 1 = raw pointer, lower = steadier but slower
        self._width = None
        self._smoothed = None
        self._last_seen = 0.0

    # ----- layout -----
    def _layout(self, width):
        """Place the buttons along the top edge as seen on screen (left to right).

        The output frame is mirrored after the menu is drawn, so the coordinates stored
        in the buttons (and used by detector.py for hit testing) are mirrored here.
        """
        if width == self._width:
            return
        self._width = width
        count = len(self.interactibles)
        button_width = max(30, min(MAX_BUTTON_WIDTH, (width - MARGIN) // count - MARGIN))
        for index, item in enumerate(self.interactibles):
            screen_x = MARGIN + index * (button_width + MARGIN)
            x = width - screen_x - button_width
            y = MARGIN
            item.points = np.array([[x, y], [x + button_width, y],
                                    [x + button_width, y + BUTTON_HEIGHT], [x, y + BUTTON_HEIGHT]])
            item.min_x, item.max_x = x, x + button_width
            item.min_y, item.max_y = y, y + BUTTON_HEIGHT

    # ----- drawing -----
    @staticmethod
    def _mirrored_text(frame, text, x0, x1, y0, y1, dark_text):
        """Centered text in a box. It is drawn mirrored so that it reads correctly after the final cv2.flip."""
        height, width = y1 - y0, x1 - x0
        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        origin = ((width - text_w) // 2, (height + text_h) // 2)
        outline = np.zeros((height, width), np.uint8)
        glyphs = np.zeros((height, width), np.uint8)
        cv2.putText(outline, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 3, cv2.LINE_AA)
        cv2.putText(glyphs, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1, cv2.LINE_AA)
        roi = frame[y0:y1, x0:x1]
        roi[cv2.flip(outline, 1) > 0] = (255, 255, 255) if dark_text else (0, 0, 0)
        roi[cv2.flip(glyphs, 1) > 0] = (0, 0, 0) if dark_text else (255, 255, 255)

    def _draw_label(self, frame, item):
        light_button = sum(item.fill_color) / 3 > 200  # Dark text on a light button, light text otherwise
        self._mirrored_text(frame, item.name, int(item.min_x), int(item.max_x),
                            int(item.min_y), int(item.max_y), dark_text=light_button)

    def _draw_brush_preview(self, frame):
        """Current pen color and size, under the buttons at the left of the screen."""
        width = frame.shape[1]
        radius = min(self.app.brush_size, 15)
        center = (width - 1 - (MARGIN + 20), BUTTON_HEIGHT + 2 * MARGIN + 18)
        cv2.circle(frame, center, radius, tuple(int(c) for c in self.app.color[::-1]), -1, cv2.LINE_AA)
        cv2.circle(frame, center, radius + 1, (255, 255, 255), 1, cv2.LINE_AA)
        x_screen, y = MARGIN + 40, center[1] - 10
        self._mirrored_text(frame, f'Size {self.app.brush_size}', width - (x_screen + 70), width - x_screen,
                            y, y + 20, dark_text=False)

    def draw_interactibles(self, frame):
        self._layout(frame.shape[1])
        for item in self.interactibles:
            color = item.fill_color if item.hover_start_time is None else item.hover_color
            cv2.fillPoly(frame, [item.points.reshape(-1, 1, 2)], color=color)
            self._draw_label(frame, item)
            if self.rgb_by_name.get(item.name) == tuple(self.app.color):  # Active pen color
                cv2.rectangle(frame, (int(item.min_x), int(item.min_y)),
                              (int(item.max_x), int(item.max_y)), (0, 255, 255), 3)
        self._draw_brush_preview(frame)
        return frame

    # ----- interaction -----
    def check_interactions(self, finger: Finger | None, frame):
        """Call once per frame; `finger` is None when nothing is pointing."""
        h, w = frame.shape[:2]
        now = time.time()
        position = None if finger is None else finger.get_tip_pos(frame_height=h, frame_width=w)
        recent = self._smoothed is not None and now - self._last_seen < self.grace_time
        if position is not None:
            if recent:  # Smooth out jitter
                sx, sy = self._smoothed
                position = (int(sx + self.smoothing * (position[0] - sx)),
                            int(sy + self.smoothing * (position[1] - sy)))
            self._smoothed, self._last_seen = position, now
        elif recent:
            position = self._smoothed  # Pointer lost for a moment: keep the last known position
        else:
            self._smoothed = None

        for item in self.interactibles:
            # Already hovering: the hitbox grows a little, so jitter at the edge does not cancel the hold
            tol = -self.hover_margin if item.hover_start_time is not None else self.hitbox_tolerance
            inside = (position is not None
                      and item.min_x + tol <= position[0] <= item.max_x - tol
                      and item.min_y + tol <= position[1] <= item.max_y - tol)
            if not inside:
                item.hover_start_time = None
                item.is_selected = False  # Leaving the button re-arms it
                continue
            if item.is_selected:
                continue
            if item.hover_start_time is None:
                item.hover_start_time = time.time()
            progress = min((time.time() - item.hover_start_time) / item.interaction_time, 1)
            cv2.ellipse(frame, position, (11, 11), 270, 0, 360 * progress + 1, (0, 255, 0), 3, cv2.LINE_AA)
            if progress >= 1:
                item.action(item.name)
                item.is_selected = True


def build_menu(app) -> CommandMenu:
    """Menu whose buttons send commands to `app` (a Coordinator)."""
    def set_color(name):
        app.submit(AppCommand(CommandKind.SET_COLOR, COLORS[name]))

    def resize(step):
        size = min(MAX_BRUSH_SIZE, max(MIN_BRUSH_SIZE, app.brush_size + step))
        app.submit(AppCommand(CommandKind.SET_BRUSH_SIZE, size))

    def undo(_):
        app.submit(AppCommand(CommandKind.UNDO))

    def clear(_):
        ids = tuple(app.store.records)
        if ids:
            app.submit(AppCommand(CommandKind.DELETE_POINTS, ids))

    buttons = [(name, rgb, set_color) for name, rgb in COLORS.items()]
    buttons += [('Size -', (90, 90, 90), lambda _: resize(-SIZE_STEP)),
                ('Size +', (90, 90, 90), lambda _: resize(SIZE_STEP)),
                ('Undo', (90, 90, 90), undo), ('Clear', (40, 40, 40), clear)]

    interactibles = []
    for name, rgb, action in buttons:
        bgr = rgb[::-1]  # OpenCV draws in BGR
        placeholder = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])  # Real position is set by _layout
        interactibles.append(Interactible(name=name, points=placeholder, action=action, fill_color=bgr,
                                          hover_color=tuple(int(c * 0.6) for c in bgr), interaction_time=1))
    return CommandMenu(app, interactibles, {name: rgb for name, rgb in COLORS.items()})
