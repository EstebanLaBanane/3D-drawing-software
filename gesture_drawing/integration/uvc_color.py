"""Astra's separate UVC RGB camera, read continuously in a thread (host receipt times)."""
import threading
import time

import cv2

WIDTH, HEIGHT, FPS = 640, 480, 30


class UvcColor:
    def __init__(self, index=0):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, FPS)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(f"Cannot open Astra UVC RGB camera {index}")
        self.condition = threading.Condition()
        self.latest = None
        self.sequence = 0
        self.consumed = 0
        self.stopped = threading.Event()
        self.failed = False
        self.thread = threading.Thread(target=self._capture, daemon=True, name="Astra RGB")
        self.thread.start()

    def _capture(self):
        while not self.stopped.is_set():
            ok, frame = self.cap.read()
            received = time.monotonic()
            with self.condition:
                if not ok:
                    self.failed = True
                    self.condition.notify_all()
                    return
                self.latest = (frame, received)
                self.sequence += 1
                self.condition.notify_all()

    def read(self, timeout=2):
        """Next frame not returned before, as (BGR image, host receipt time)."""
        with self.condition:
            ready = self.condition.wait_for(lambda: self.failed or self.sequence > self.consumed, timeout)
            if not ready or self.failed:
                raise RuntimeError("Astra UVC RGB frame unavailable")
            self.consumed = self.sequence
            frame, timestamp = self.latest
            if frame.shape != (HEIGHT, WIDTH, 3):
                raise RuntimeError("Astra UVC must deliver 640x480 RGB for factory registration")
            return frame.copy(), timestamp

    def release(self):
        self.stopped.set()
        self.thread.join(timeout=2)
        self.cap.release()
        if self.thread.is_alive():
            self.thread.join(timeout=2)
