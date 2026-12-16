"""Command-only controls in display coordinates; no access to drawing stores."""
import time
import cv2
from extensions.contracts import AppCommand, CommandKind


class Controls:
    def __init__(self, submit):
        self.submit = submit
        self.widgets = []; self.hover = None; self.since = 0; self.activated = False

    def layout(self, width, height):
        # Keep the drawing area free of buttons and pointer capture zones.
        self.widgets = []

    def hit(self, pointer):
        if pointer is None: return None
        x, y = pointer
        return next((i for i, (box, *_) in enumerate(self.widgets)
                     if box[0] <= x <= box[2] and box[1] <= y <= box[3]), None)

    def pointer(self, pointer, now=None):
        now = time.monotonic() if now is None else now
        hit = self.hit(pointer)
        if hit != self.hover:
            self.hover = hit; self.since = now; self.activated = False
        if hit is not None and not self.activated and now-self.since >= 2:
            self.activate(hit); self.activated = True
        return hit is not None

    def activate(self, index):
        _, _, kind, value = self.widgets[index]
        self.submit(AppCommand(kind, value))

    def mouse(self, event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONUP:
            hit = self.hit((x, y))
            if hit is not None: self.activate(hit)

    def key(self, key, state):
        command = {
            ord('1'): AppCommand(CommandKind.SET_MODE, '2D'),
            ord('2'): AppCommand(CommandKind.SET_MODE, '3D'),
            ord('m'): AppCommand(CommandKind.SET_MODE, '3D' if state.mode == '2D' else '2D'),
            ord('f'): AppCommand(CommandKind.SET_FILTER_MODE,
                                'ONE_EURO' if (state.pending_filter_mode or state.filter_mode) == 'EMA' else 'EMA'),
            ord('z'): AppCommand(CommandKind.UNDO), 26: AppCommand(CommandKind.UNDO),
            ord('q'): AppCommand(CommandKind.QUIT), 27: AppCommand(CommandKind.QUIT),
        }.get(key)
        if command is not None: self.submit(command)

    def draw(self, frame, state):
        title = f'{state.mode} | {state.filter_mode} | {state.tracking_status} | {state.point_count} points'
        if state.pending_filter_mode: title += f' | pending: {state.pending_filter_mode}'
        cv2.putText(frame, title, (10, 22), 0, .5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, '1:2D  2:3D  F:filter  Z:undo  Q:quit', (10, 44), 0, .45, (255, 255, 255), 1)
        if state.diagnostic:
            # Wrap diagnostics so a rejected request is visible on a VGA frame.
            for i in range(0, len(state.diagnostic), 75):
                cv2.putText(frame, state.diagnostic[i:i+75], (10, 65+(i//75)*18), 0, .4, (0, 180, 255), 1)
