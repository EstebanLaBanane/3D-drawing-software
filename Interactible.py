import cv2
import time
import numpy as np

from Hand import Hand, Finger

class Interactible:
    def __init__(self, name, points : np.ndarray,action , fill_color=(0, 255, 0, 50), hover_color = (0,255,0,100), interaction_time = 2):
        self.name = name
        self.points = points
        self.max_x = points[:, 0].max()
        self.min_x = points[:, 0].min()
        self.max_y = points[:, 1].max()
        self.min_y = points[:, 1].min()
        self.fill_color = fill_color
        self.hover_color = hover_color
        self.hover_start_time : float | None = None
        self.interaction_time = interaction_time # Seconds
        self.action = action  # Placeholder for the action to be performed when the object is interacted with
        self.is_selected = False

class Menu:
    def __init__(self, interactibles : list[Interactible], hitbox_tolerance : int = 5):
        self.interactibles = interactibles
        self.hitbox_tolerance = hitbox_tolerance

    def draw_interactibles(self, frame : cv2.typing.MatLike)-> cv2.typing.MatLike:
        for interactible in self.interactibles:
            if interactible.hover_start_time is not None:
                cv2.fillPoly(frame, [interactible.points.reshape(-1, 1, 2)], color=interactible.hover_color)
            else:
                cv2.fillPoly(frame, [interactible.points.reshape(-1, 1, 2)], color=interactible.fill_color)

        return frame

    def check_interactions(self, finger : Finger | None, frame : cv2.typing.MatLike):

        if finger is None:
            for interactible in self.interactibles:
                interactible.hover_start_time = None
            return
        
        h, w, _ = frame.shape
        fingertip_position = finger.get_tip_pos(frame_height=h, frame_width=w)
        fingertip_x, fingertip_y = fingertip_position[0],fingertip_position[1]
        for interactible in self.interactibles:
            if not interactible.is_selected and fingertip_x <= interactible.max_x-self.hitbox_tolerance and fingertip_x >= interactible.min_x+self.hitbox_tolerance and fingertip_y <= interactible.max_y-self.hitbox_tolerance and fingertip_y >= interactible.min_y+self.hitbox_tolerance:

                if interactible.hover_start_time is None:
                    interactible.hover_start_time = time.time()

                center = (fingertip_x, fingertip_y)
                elapsed_time = time.time() - interactible.hover_start_time
                interaction_time_percentage = elapsed_time/interactible.interaction_time
                thickness = 3            # Line thickness (use -1 for a filled pie slice)
                radius = finger.tip_radius+thickness*2
                axes = (radius, radius)  # Equal axes make a circle
                angle = 270                # Rotation of the ellipse in degrees
                startAngle = 0           # Starting angle of the arc
                endAngle = (360 * interaction_time_percentage)+1
                color = (0, 255, 0)      # Green in BGR

                # Draw the incomplete circle
                cv2.ellipse(frame, center, axes, angle, startAngle, endAngle, color, thickness, cv2.LINE_AA)

                if interaction_time_percentage >=1:
                    interactible.action(interactible.name)
                    interactible.is_selected = True


            else:
                interactible.hover_start_time = None