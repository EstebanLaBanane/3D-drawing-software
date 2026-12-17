"""Optional Orbbec Astra capture through OpenNI2 (ctypes, Orbbec OpenNI 2.3 headers).

No SDK is loaded on import. Depth is registered to the RGB image and given in mm.
Native RGB-D pairs frames by device timestamps; a separate UVC RGB camera is paired
by host receipt time, within 50 ms.
"""
import ctypes as C
import os
import time
from pathlib import Path

import cv2
import numpy as np

from gesture_drawing.contracts import Calibration

# Values from OniCAPI.h, OniCEnums.h and OniCProperties.h
ONI_API_VERSION = 2003
SENSOR_COLOR, SENSOR_DEPTH = 2, 3
PIXEL_DEPTH_1_MM, PIXEL_DEPTH_100_UM, PIXEL_RGB888 = 100, 101, 200
STREAM_VIDEO_MODE, STREAM_MIRRORING = 3, 7
DEVICE_IMAGE_REGISTRATION, REGISTRATION_DEPTH_TO_COLOR = 5, 1
DEVICE_CAMERA_PARAMS = 14  # Orbbec factory calibration (OBCameraParams)
WIDTH, HEIGHT, FPS = 640, 480, 30
PAIRING_NATIVE_US = 16667  # Half a 30 Hz period, device clock in microseconds
PAIRING_UVC_S = 0.050  # Host receipt time


class VideoMode(C.Structure):
    _fields_ = [
        ("pixelFormat", C.c_int),
        ("resolutionX", C.c_int),
        ("resolutionY", C.c_int),
        ("fps", C.c_int),
    ]


class SensorInfo(C.Structure):
    _fields_ = [("sensorType", C.c_int), ("count", C.c_int), ("modes", C.POINTER(VideoMode))]


class Frame(C.Structure):
    _fields_ = [
        ("dataSize", C.c_int),
        ("data", C.c_void_p),
        ("sensorType", C.c_int),
        ("timestamp", C.c_uint64),
        ("frameIndex", C.c_int),
        ("width", C.c_int),
        ("height", C.c_int),
        ("videoMode", VideoMode),
        ("croppingEnabled", C.c_int),
        ("cropOriginX", C.c_int),
        ("cropOriginY", C.c_int),
        ("stride", C.c_int),
    ]


class CameraParams(C.Structure):
    _fields_ = [
        ("left", C.c_float * 4),
        ("right", C.c_float * 4),
        ("rotation", C.c_float * 9),
        ("translation", C.c_float * 3),
        ("left_distortion", C.c_float * 5),
        ("right_distortion", C.c_float * 5),
    ]


SIGNATURES = {
    "oniInitialize": (C.c_int, [C.c_int]),
    "oniShutdown": (None, []),
    "oniGetExtendedError": (C.c_char_p, []),
    "oniDeviceOpen": (C.c_int, [C.c_char_p, C.POINTER(C.c_void_p)]),
    "oniDeviceClose": (C.c_int, [C.c_void_p]),
    "oniDeviceGetSensorInfo": (C.POINTER(SensorInfo), [C.c_void_p, C.c_int]),
    "oniDeviceCreateStream": (C.c_int, [C.c_void_p, C.c_int, C.POINTER(C.c_void_p)]),
    "oniDeviceIsImageRegistrationModeSupported": (C.c_int, [C.c_void_p, C.c_int]),
    "oniDeviceEnableDepthColorSync": (C.c_int, [C.c_void_p]),
    "oniDeviceGetProperty": (C.c_int, [C.c_void_p, C.c_int, C.c_void_p, C.POINTER(C.c_int)]),
    "oniDeviceSetProperty": (C.c_int, [C.c_void_p, C.c_int, C.c_void_p, C.c_int]),
    "oniStreamSetProperty": (C.c_int, [C.c_void_p, C.c_int, C.c_void_p, C.c_int]),
    "oniStreamStart": (C.c_int, [C.c_void_p]),
    "oniStreamStop": (None, [C.c_void_p]),
    "oniStreamDestroy": (None, [C.c_void_p]),
    "oniWaitForAnyStream": (C.c_int, [C.POINTER(C.c_void_p), C.c_int, C.POINTER(C.c_int), C.c_int]),
    "oniStreamReadFrame": (C.c_int, [C.c_void_p, C.POINTER(C.POINTER(Frame))]),
    "oniFrameRelease": (None, [C.POINTER(Frame)]),
}


def load_sdk(directory=None):
    """Load OpenNI2 from `directory` or the OPENNI2_REDIST(64) environment variable."""
    directory = directory or os.environ.get("OPENNI2_REDIST64") or os.environ.get("OPENNI2_REDIST")
    if not directory:
        raise RuntimeError("OpenNI2 runtime not configured. Use --openni PATH (folder containing OpenNI2.dll).")
    folder = Path(directory).expanduser().resolve()
    dll = folder / ("OpenNI2.dll" if os.name == "nt" else "libOpenNI2.so")
    if not dll.is_file():
        raise RuntimeError(f"OpenNI2 library missing: {dll}")
    # Keep the DLL search handle alive for delayed driver/dependency loading.
    search = os.add_dll_directory(str(folder)) if os.name == "nt" else None
    try:
        lib = C.CDLL(str(dll))
    except OSError:
        if search:
            search.close()
        raise
    for name, (result, args) in SIGNATURES.items():
        function = getattr(lib, name)
        function.restype = result
        function.argtypes = args
    return lib, search


def decode_frame(frame):
    """Copy a frame before oniFrameRelease, respecting row padding and depth units.

    Returns a BGR uint8 image, or float32 depth in mm with NaN where unknown.
    """
    fmt = frame.videoMode.pixelFormat
    if frame.croppingEnabled or frame.width <= 0 or frame.height <= 0:
        raise RuntimeError("Cropped/empty OpenNI frame is unsupported")
    if fmt not in (PIXEL_DEPTH_1_MM, PIXEL_DEPTH_100_UM, PIXEL_RGB888):
        raise RuntimeError(f"Unsupported OpenNI pixel format: {fmt}")
    channels, dtype = (3, np.uint8) if fmt == PIXEL_RGB888 else (1, np.uint16)
    row_bytes = frame.width * channels * np.dtype(dtype).itemsize
    if not frame.data or frame.stride < row_bytes or frame.dataSize < frame.stride * frame.height:
        raise RuntimeError("Invalid OpenNI frame buffer/stride")
    raw = np.ctypeslib.as_array((C.c_ubyte * frame.dataSize).from_address(frame.data))
    packed = raw[: frame.stride * frame.height].reshape(frame.height, frame.stride)[:, :row_bytes].copy()
    if fmt == PIXEL_RGB888:
        return packed.reshape(frame.height, frame.width, 3)[:, :, ::-1].copy()
    depth = packed.view(np.uint16).reshape(frame.height, frame.width).astype(np.float32)
    if fmt == PIXEL_DEPTH_100_UM:
        depth *= 0.1
    depth[depth <= 0] = np.nan
    return depth


class AstraOpenNIProvider:
    """Aligned 640x480 RGB-D frames: read() -> (BGR image, depth in mm, Calibration)."""

    def __init__(self, directory=None, uri=None, timeout_ms=2000, color_index=0, mirrored=True):
        self.lib, self.search = load_sdk(directory)
        self.device = C.c_void_p()
        self.streams = []
        self.initialized = False
        self.timeout_ms = timeout_ms
        self.last_timestamp = -1
        self.uvc = None
        self.mirrored = mirrored  # The Astra image is selfie-like: hand labels must not be swapped
        try:
            self._open(uri, color_index)
        except BaseException:
            self.release()
            raise

    def _open(self, uri, color_index):
        self.check(self.lib.oniInitialize(ONI_API_VERSION), "initialize OpenNI2")
        self.initialized = True
        self.check(self.lib.oniDeviceOpen(uri.encode() if uri else None, C.byref(self.device)), "open Astra")
        for sensor, fmt in ((SENSOR_DEPTH, PIXEL_DEPTH_1_MM), (SENSOR_COLOR, PIXEL_RGB888)):
            info = self.lib.oniDeviceGetSensorInfo(self.device, sensor)
            if not info:
                if sensor == SENSOR_COLOR:  # This Astra exposes RGB as a separate UVC camera
                    from .uvc_color import UvcColor

                    self.uvc = UvcColor(color_index)
                    break
                raise RuntimeError("Astra depth sensor is unavailable")
            self._create_stream(sensor, fmt, info.contents)
        if not self.lib.oniDeviceIsImageRegistrationModeSupported(self.device, REGISTRATION_DEPTH_TO_COLOR):
            raise RuntimeError("Astra depth-to-color registration is unavailable")
        registration = C.c_int(REGISTRATION_DEPTH_TO_COLOR)
        self.check(
            self.lib.oniDeviceSetProperty(
                self.device, DEVICE_IMAGE_REGISTRATION, C.byref(registration), C.sizeof(registration)
            ),
            "register depth to RGB",
        )
        if self.uvc is None:
            self.check(self.lib.oniDeviceEnableDepthColorSync(self.device), "synchronize depth/RGB")
        self._read_calibration()
        for stream in self.streams:
            self.check(self.lib.oniStreamStart(stream), "start stream")

    def _create_stream(self, sensor, fmt, info):
        modes = [info.modes[i] for i in range(info.count)]
        wanted = (fmt, WIDTH, HEIGHT, FPS)
        mode = next((m for m in modes if (m.pixelFormat, m.resolutionX, m.resolutionY, m.fps) == wanted), None)
        if mode is None:
            raise RuntimeError(f"Astra sensor {sensor} has no {WIDTH}x{HEIGHT}@{FPS} format {fmt}")
        stream = C.c_void_p()
        self.check(self.lib.oniDeviceCreateStream(self.device, sensor, C.byref(stream)), "create stream")
        self.streams.append(stream)
        self.check(
            self.lib.oniStreamSetProperty(stream, STREAM_VIDEO_MODE, C.byref(mode), C.sizeof(mode)),
            "set VGA mode",
        )
        mirror = C.c_int(0)
        self.check(
            self.lib.oniStreamSetProperty(stream, STREAM_MIRRORING, C.byref(mirror), C.sizeof(mirror)),
            "disable stream mirror",
        )

    def _read_calibration(self):
        """Factory RGB intrinsics and the undistortion maps shared by color and depth."""
        params = CameraParams()
        size = C.c_int(C.sizeof(params))
        self.check(
            self.lib.oniDeviceGetProperty(self.device, DEVICE_CAMERA_PARAMS, C.byref(params), C.byref(size)),
            "read factory calibration",
        )
        values = np.array(params.right, dtype=float)
        if size.value != C.sizeof(params) or not np.isfinite(values).all() or min(values[:2]) <= 0:
            raise RuntimeError("Invalid Astra RGB factory calibration")
        self.calibration = Calibration(*values)
        k = np.array([[values[0], 0, values[2]], [0, values[1], values[3]], [0, 0, 1]])
        distortion = np.array(params.right_distortion, dtype=float)
        if not np.isfinite(distortion).all():
            raise RuntimeError("Invalid RGB distortion")
        self.maps = cv2.initUndistortRectifyMap(k, distortion, None, k, (WIDTH, HEIGHT), cv2.CV_32FC1)

    def check(self, status, action):
        if status:
            error = self.lib.oniGetExtendedError() or b"OpenNI error"
            raise RuntimeError(f"Cannot {action}: {error.decode(errors='replace')} (status {status})")

    def read_stream(self, stream, timeout):
        handles = (C.c_void_p * 1)(stream)
        index = C.c_int()
        self.check(self.lib.oniWaitForAnyStream(handles, 1, C.byref(index), timeout), "wait for frame")
        frame = C.POINTER(Frame)()
        self.check(self.lib.oniStreamReadFrame(stream, C.byref(frame)), "read frame")
        try:
            return decode_frame(frame.contents), frame.contents.timestamp
        finally:
            self.lib.oniFrameRelease(frame)

    def read(self):
        deadline = time.monotonic() + self.timeout_ms / 1000

        def fetch(i):
            remaining = int((deadline - time.monotonic()) * 1000)
            if remaining <= 0:
                raise RuntimeError("Astra timed out waiting for synchronized fresh RGB-D")
            return self.read_stream(self.streams[i], remaining)

        depth, td = fetch(0)
        if self.uvc is not None:
            received = time.monotonic()
            color, tc = self.uvc.read(self.timeout_ms / 1000)
            # Separate UVC/OpenNI clocks cannot prove exposure synchronization.
            # Accept only fresh samples close in host receipt time; never reuse RGB.
            while abs(received - tc) > PAIRING_UVC_S or td <= self.last_timestamp:
                if received <= tc:
                    depth, td = fetch(0)
                    received = time.monotonic()
                else:
                    color, tc = self.uvc.read(max(0.001, deadline - time.monotonic()))
                if time.monotonic() >= deadline:
                    raise RuntimeError("Astra RGB/depth host pairing exceeded 50 ms")
            self.last_timestamp = td
            return self.rectify(color, depth)
        color, tc = fetch(1)
        while abs(td - tc) > PAIRING_NATIVE_US or min(td, tc) <= self.last_timestamp:
            if td <= tc:
                depth, td = fetch(0)
            else:
                color, tc = fetch(1)
        self.last_timestamp = min(td, tc)
        return self.rectify(color, depth)

    def rectify(self, color, depth):
        color = cv2.remap(color, *self.maps, cv2.INTER_LINEAR)
        depth = cv2.remap(
            depth, *self.maps, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan")
        )
        return color, depth, self.calibration

    def release(self):
        if self.uvc is not None:
            self.uvc.release()
            self.uvc = None
        for stream in reversed(self.streams):
            self.lib.oniStreamStop(stream)
            self.lib.oniStreamDestroy(stream)
        self.streams.clear()
        if self.device:
            self.lib.oniDeviceClose(self.device)
            self.device = C.c_void_p()
        if self.initialized:
            self.lib.oniShutdown()
            self.initialized = False
        if self.search:
            self.search.close()
            self.search = None
