class Finger:
    def __init__(self, name: str, body : list, tip):
        self.name = name
        self.body = body  # List to hold the landmarks of the finger
        self.tip = tip  # The tip landmark of the finger
        self.tip_radius = 5

    def get_tip_pos(self,frame_height : int, frame_width : int) -> tuple[int, int]:
        """ Returns the position of the tip landmark converted in pixels. """
        return int(self.tip.x * frame_width), int(self.tip.y * frame_height)
class Hand:
    def __init__(self, color, side):
        # Color in BGR format for drawing the hand landmarks and connections
        self.color = color
        self.side = side
        # Instantiate the fingers of the hand using the provided landmarks in a dictionary format {"thumb": Finger, "index": Finger, ...}
        self.fingers = {}
        self.palm = []  # Landmarks for the palm
        self.current_gesture = "Undetermined"

    def extract_fingers(self, landmarks) -> dict[str, Finger]:
        """ Extracts the fingers from the hand landmarks and returns them in a dictionary format. """
        fingers = {}
        # Define the indices for each finger's landmarks based on MediaPipe's hand landmark model
        finger_indices = {
            "thumb": [1,2, 3, 4],
            "index": [6, 7, 8],
            "middle": [10, 11, 12],
            "ring": [14, 15, 16],
            "pinky": [18, 19, 20]
        }
        for finger_name, indices in finger_indices.items():
            body = [landmarks[i] for i in indices[:-1]]  # All but the last index for the body
            tip = landmarks[indices[-1]]  # The last index is the tip
            fingers[finger_name] = Finger(finger_name, body, tip)
        return fingers

    def get_landmark_positions(self, frame_height: int, frame_width: int) -> list[tuple[int, int]]:
        """ Returns the positions of all landmarks in pixels. """
        positions = []
        for finger in self.fingers.values():
            positions.append(finger.get_tip_pos(frame_height, frame_width))
            for landmark in finger.body:
                positions.append((int(landmark.x * frame_width), int(landmark.y * frame_height)))
        for palm_landmark in self.palm:
            positions.append((int(palm_landmark.x * frame_width), int(palm_landmark.y * frame_height)))
        return positions

    def update_landmarks(self, landmarks):
        self.fingers = self.extract_fingers(landmarks)
        self.palm = [landmarks[0], landmarks[5], landmarks[9], landmarks[13], landmarks[17]]  # Landmarks for the palm

    def euclidian_distance(self, point1: tuple[int, int], point2: tuple[int, int]) -> float:
        """ Returns the Euclidean distance between two points in pixels. """
        return ((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2) ** 0.5

    def get_fingertip_distances(self, frame_height: int, frame_width: int) -> dict[str, float]:
        """ Returns the Euclidean distance between the tips of two fingers in pixels. """
        thumb_pos = self.fingers['thumb'].get_tip_pos(frame_height, frame_width)
        index_pos = self.fingers['index'].get_tip_pos(frame_height, frame_width)
        middle_pos = self.fingers['middle'].get_tip_pos(frame_height, frame_width)
        ring_pos = self.fingers['ring'].get_tip_pos(frame_height, frame_width)
        pinky_pos = self.fingers['pinky'].get_tip_pos(frame_height, frame_width)

        distances = {
            'thumb_index': self.euclidian_distance(thumb_pos, index_pos),
            'thumb_middle': self.euclidian_distance(thumb_pos, middle_pos),
            'thumb_ring': self.euclidian_distance(thumb_pos, ring_pos),
            'thumb_pinky': self.euclidian_distance(thumb_pos, pinky_pos),
            'index_middle': self.euclidian_distance(index_pos, middle_pos),
            'middle_ring': self.euclidian_distance(middle_pos, ring_pos),
            'ring_pinky': self.euclidian_distance(ring_pos, pinky_pos),
            'palm_width': abs(int((self.palm[1].x - self.palm[4].x) * frame_width))
        }

        return distances

    def get_hand_gesture(self, frame_height: int, frame_width: int) -> str:
        finger_distances = self.get_fingertip_distances(frame_height, frame_width)

        thumb_index_ratio = finger_distances['thumb_index'] / (finger_distances['palm_width'] + 1e-5)
        thumb_middle_ratio = finger_distances['thumb_middle'] / (finger_distances['palm_width'] + 1e-5)
        thumb_ring_ratio = finger_distances['thumb_ring'] / (finger_distances['palm_width'] + 1e-5)
        thumb_pinky_ratio = finger_distances['thumb_pinky'] / (finger_distances['palm_width'] + 1e-5)

        index_middle_ratio = finger_distances['index_middle'] / (finger_distances['palm_width'] + 1e-5)
        middle_ring_ratio = finger_distances['middle_ring'] / (finger_distances['palm_width'] + 1e-5)
        ring_pinky_ratio = finger_distances['ring_pinky'] / (finger_distances['palm_width'] + 1e-5)

        # print(f"Ratios for {self.side} hand: Thumb-Index: {thumb_index_ratio:.2f}, Thumb-Middle: {thumb_middle_ratio:.2f}, Thumb-Ring: {thumb_ring_ratio:.2f}, Thumb-Pinky: {thumb_pinky_ratio:.2f}")
        # print(f"Ratios for {self.side} hand: Index-Middle: {index_middle_ratio:.2f}, Middle-Ring: {middle_ring_ratio:.2f}, Ring-Pinky: {ring_pinky_ratio:.2f}")


        if index_middle_ratio < 0.6 and middle_ring_ratio < 0.6 and ring_pinky_ratio < 0.6:
            # Four fingers folded
            # Check if thumb is also folded
            if thumb_index_ratio < 1 and thumb_middle_ratio < 1.3 and thumb_ring_ratio < 1.5 and thumb_pinky_ratio < 1.75:
                return "Fist"
            else:
                return "Thumb Up"

        elif middle_ring_ratio < 0.45 and ring_pinky_ratio < 0.45:
            # Three fingers folded
            if  thumb_middle_ratio < 1 and thumb_ring_ratio < 1.4 and thumb_pinky_ratio < 1.65:
                return "Pointing"
            else:
                return "L"

        elif ring_pinky_ratio < 0.45:
            # Two fingers folded
            if thumb_ring_ratio < 1.4 and thumb_pinky_ratio < 1.65:
                if index_middle_ratio < 0.6:
                    return "Erase"
                else:
                    return "Peace"

        return "Undetermined"   