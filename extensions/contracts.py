from dataclasses import dataclass
from enum import Enum

class CommandKind(str, Enum):
    SET_MODE='SET_MODE'
    SET_FILTER_MODE='SET_FILTER_MODE'
    SET_COLOR='SET_COLOR'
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

@dataclass(frozen=True)
class Calibration:
    fx: float
    fy: float
    cx: float
    cy: float
