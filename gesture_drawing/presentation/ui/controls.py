"""Keyboard shortcuts and the status line; commands only, no access to drawing stores."""
import cv2

from gesture_drawing.contracts import AppCommand, CommandKind

CTRL_Z, ESCAPE = 26, 27
WHITE, ORANGE = (255, 255, 255), (0, 180, 255)


class Controls:
    def __init__(self, submit):
        self.submit = submit

    def key(self, key, state):
        """Translate a cv2.waitKey code into a command, using the current UiState."""
        other_filter = "ONE_EURO" if (state.pending_filter_mode or state.filter_mode) == "EMA" else "EMA"
        command = {
            ord("1"): AppCommand(CommandKind.SET_MODE, "2D"),
            ord("2"): AppCommand(CommandKind.SET_MODE, "3D"),
            ord("m"): AppCommand(CommandKind.SET_MODE, "3D" if state.mode == "2D" else "2D"),
            ord("f"): AppCommand(CommandKind.SET_FILTER_MODE, other_filter),
            ord("z"): AppCommand(CommandKind.UNDO),
            CTRL_Z: AppCommand(CommandKind.UNDO),
            ord("q"): AppCommand(CommandKind.QUIT),
            ESCAPE: AppCommand(CommandKind.QUIT),
        }.get(key)
        if command is not None:
            self.submit(command)

    def draw(self, frame, state):
        """Status line, key reminder and diagnostics, drawn on the mirrored frame."""
        title = f"{state.mode} | {state.filter_mode} | {state.tracking_status} | {state.point_count} points"
        if state.pending_filter_mode:
            title += f" | pending: {state.pending_filter_mode}"
        cv2.putText(frame, title, (10, 22), 0, 0.5, WHITE, 1, cv2.LINE_AA)
        cv2.putText(frame, "1:2D  2:3D  F:filter  Z:undo  Q:quit", (10, 44), 0, 0.45, WHITE, 1)
        # Wrap diagnostics so a rejected request stays visible on a VGA frame.
        for i in range(0, len(state.diagnostic), 75):
            line = state.diagnostic[i : i + 75]
            cv2.putText(frame, line, (10, 65 + (i // 75) * 18), 0, 0.4, ORANGE, 1)
