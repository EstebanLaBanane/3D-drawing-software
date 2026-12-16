from collections import deque
import numpy as np
from extensions.contracts import AppCommand,CommandKind,UiState,DEFAULT_BRUSH_SIZE,MIN_BRUSH_SIZE,MAX_BRUSH_SIZE
from extensions.data.drawing_store import DrawingStore
from .palm_gesture import GestureState
from .transform.pose import wheel_pose
from .transform.engine import TransformSession

class Coordinator:
    def __init__(self,depth_available=False):
        self.stores={'2D':DrawingStore(2,min_step=3),'3D':DrawingStore(3)}
        self.mode='2D'; self.filter_mode='EMA'; self.pending=None
        self.color=(255,255,255); self.brush_size=DEFAULT_BRUSH_SIZE; self.session=None; self.queue=deque()
        self.gestures=GestureState(); self.palms=GestureState()
        self.depth_available=depth_available; self.camera_available=True
        self.quit=False; self.suppressed=False; self.diagnostic=''; self.tracking='missing'
    @property
    def store(self): return self.stores[self.mode]
    def submit(self,command): self.queue.append(command)
    def finish(self):
        if self.session: self.session.commit(self.store); self.session=None
        self.store.finish()
        if self.pending: self.filter_mode=self.pending; self.pending=None
    def get_ui_state(self):
        return UiState(self.mode,self.filter_mode,self.pending,self.color,self.session is not None,
                       self.tracking,len(self.store.records),bool(self.store.history),self.camera_available,self.diagnostic,self.brush_size)
    def arrays(self):
        if self.session: return self.session.ids,self.session.preview.copy(),self.session.colors.copy()
        return self.store.arrays()
    def sizes(self,ids): return self.store.sizes_for(ids)
    # [3D-EXT: AH-04, SV-05] The 3D eraser used to be disabled because the coordinator did
    # not know which points were visible. A separate algorithm selects them from the current
    # depth; deletion stays here and is grouped as one continuous gesture for Undo.
    def erase_visible(self, ids):
        if self.mode == '3D' and self.session is None and not self.suppressed and not self.quit:
            self.store.delete(ids)
    def commands(self):
        commands=list(self.queue); self.queue.clear(); skip=False
        priority={CommandKind.QUIT:0,CommandKind.SET_MODE:1,CommandKind.UNDO:2}
        for cmd in sorted(commands,key=lambda c:priority.get(c.kind,3)):
            try:
                kind=CommandKind(cmd.kind); value=cmd.payload
                if kind==CommandKind.QUIT: self.finish(); self.quit=True; return True
                if kind==CommandKind.SET_MODE:
                    if value not in self.stores: raise ValueError('Unknown mode')
                    if value=='3D' and not self.depth_available: raise ValueError('3D requires an aligned RGB-D source')
                    self.finish(); self.mode=value; self.gestures=GestureState(); self.palms=GestureState(); skip=True
                elif kind==CommandKind.UNDO:
                    self.finish(); self.store.undo(); self.suppressed=True; skip=True
                elif kind==CommandKind.SET_FILTER_MODE:
                    if value not in ('EMA','ONE_EURO'): raise ValueError('Unknown filter')
                    if self.session: self.pending=value
                    else: self.filter_mode=value
                elif kind==CommandKind.SET_COLOR:
                    if len(value)!=3 or any(type(v)!=int or not 0<=v<=255 for v in value): raise ValueError('Invalid RGB')
                    self.store.finish()
                    self.color=tuple(value)
                elif kind==CommandKind.SET_BRUSH_SIZE:
                    if type(value)!=int or not MIN_BRUSH_SIZE<=value<=MAX_BRUSH_SIZE: raise ValueError('Invalid brush size')
                    self.store.finish()  # The next stroke starts with the new size
                    self.brush_size=value
                elif kind==CommandKind.DELETE_POINTS:
                    ids=tuple(value)
                    if any(i not in self.store.records for i in ids): raise ValueError('Unknown point ID')
                    self.finish(); self.store.delete(ids); self.store.finish(); skip=True
                self.diagnostic=''
            except (ValueError,TypeError) as error: self.diagnostic=str(error)
        return skip
    def step(self,hands,t,captured=False,skip=False,preconfirmed=False,held_right=False,held_left=False):
        # hands: side -> (legacy label, open signal, current mode landmarks)
        skip=self.commands() or skip
        self.gestures.missing(hands); self.palms.missing(hands)
        # Robust tracking already debounces gestures; do not add another 10 frames.
        labels={s:h[0] if preconfirmed else self.gestures.update(s,h[0]) for s,h in hands.items()}
        palms={s:h[1] if preconfirmed else self.palms.update(s,h[1]) for s,h in hands.items()}
        both=len(hands)==2 and all(palms.get(s) is True for s in ('Left','Right'))
        right=hands.get('Right'); left=hands.get('Left')
        # The right hand only draws, the left hand only erases (and presses buttons).
        drawing=right is not None and labels.get('Right')=='Pointing'
        erasing=left is not None and labels.get('Left')=='Erase'
        editing=both or drawing or erasing
        if self.suppressed:
            if not editing and not held_right and not held_left: self.suppressed=False
            skip=True
        if self.quit or skip: return
        self.tracking='valid' if hands else 'missing'
        if self.session and not both:
            self.finish(); return
        if both:
            try: pose=wheel_pose(hands['Left'][2],hands['Right'][2])
            except ValueError:
                self.tracking='invalid'; return
            if not self.session: self.session=TransformSession(self.store,pose,t,self.filter_mode)
            else:
                try: self.session.update(pose,t)
                except ValueError: self.tracking='invalid'
            return
        # One action at a time: erasing pauses drawing, including during a brief loss
        # of the left hand, so each gesture stays a single Undo step.
        pending=self.store.pending[0] if self.store.pending else None
        if erasing:
            p=left[2][8]
            # In 3D the visible IDs are deleted through erase_visible after this step.
            if self.mode=='2D' and np.isfinite(p).all():
                ids,positions,_=self.store.arrays()
                self.store.delete([i for i,x in zip(ids,positions) if np.linalg.norm(x-p)<=20])
            return
        if held_left and pending=='delete': return
        if drawing and not captured:
            p=right[2][8]
            if np.isfinite(p).all(): self.store.add(p,self.color,self.brush_size)
            return
        if not (held_right and pending=='add'): self.store.finish()
