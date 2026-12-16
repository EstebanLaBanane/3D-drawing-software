from dataclasses import dataclass
from enum import Enum

# Brush size: radius in pixels of a drawn point in 2D, and the scale (size / default) of its disk in 3D.
DEFAULT_BRUSH_SIZE, MIN_BRUSH_SIZE, MAX_BRUSH_SIZE = 3, 1, 21

class CommandKind(str, Enum):
    SET_MODE='SET_MODE'
    SET_FILTER_MODE='SET_FILTER_MODE'
    SET_COLOR='SET_COLOR'
    SET_BRUSH_SIZE='SET_BRUSH_SIZE'
    UNDO='UNDO'
    DELETE_POINTS='DELETE_POINTS'
    QUIT='QUIT'

@dataclass(frozen=True)
class AppCommand:
    kind: CommandKind
    payload: object = None

@dataclass(frozen=True)
class UiState:
    mode: str
    filter_mode: str
    pending_filter_mode: str | None
    current_color: tuple
    is_transforming: bool
    tracking_status: str
    point_count: int
    can_undo: bool
    camera_available: bool
    diagnostic: str = ''
    brush_size: int = DEFAULT_BRUSH_SIZE

@dataclass(frozen=True)
class Calibration:
    fx: float
    fy: float
    cx: float
    cy: float
