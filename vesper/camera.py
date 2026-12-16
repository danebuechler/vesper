"""Webcam capture on a background thread (OpenCV, V4L2 backend).

The thread always holds only the newest frame, so the tracker never works on a
stale one. Each frame carries a monotonic capture timestamp for latency numbers.
Frames live in memory only: nothing is written to disk or sent anywhere.
"""
from __future__ import annotations

import logging
import re
import subprocess
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger("vesper.camera")


class CameraError(RuntimeError):
    pass


@dataclass(frozen=True)
class Frame:
    image: np.ndarray  # BGR
    t: float           # time.monotonic() when the frame was dequeued
    seq: int


class Camera:
    def __init__(self, device: str = "/dev/video0", width: int = 640, height: int = 480,
                 fps: int = 30, fourcc: str = "MJPG", open_timeout_s: float = 3.0,
                 v4l2_controls: dict | None = None):
        self.device, self.width, self.height, self.fps = device, width, height, fps
        self.fourcc, self.open_timeout_s = fourcc, open_timeout_s
        self.v4l2_controls = v4l2_controls or {}
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._cond = threading.Condition()
        self._latest: Frame | None = None
        self._stop = threading.Event()
        self.error: str | None = None

    def start(self) -> "Camera":
        m = re.fullmatch(r"/dev/video(\d+)", str(self.device))
        source = int(m.group(1)) if m else self.device
        cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise CameraError(
                f"could not open camera {self.device} with the V4L2 backend. Check that it exists "
                f"(v4l2-ctl --list-devices), that no other app is using it, and that you can read it.")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        # 2 buffers: with 1 the driver has nowhere to put the next frame while we read,
        # so it drops every other one (15 fps). The reader thread drains continuously,
        # so frames never go stale.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        self._apply_controls()

        deadline = time.monotonic() + self.open_timeout_s
        ok = False
        while time.monotonic() < deadline and not ok:
            ok, img = cap.read()
        if not ok:
            cap.release()
            raise CameraError(f"camera {self.device} opened but delivered no frames within "
                              f"{self.open_timeout_s:.1f}s")
        self.height, self.width = img.shape[:2]
        fcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        log.info("camera %s: %dx%d %s @ %.0f fps", self.device, self.width, self.height,
                 "".join(chr((fcc >> 8 * i) & 0xFF) for i in range(4)), cap.get(cv2.CAP_PROP_FPS))
        self._cap = cap
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)
        self._thread.start()
        return self

    def _apply_controls(self) -> None:
        """Set V4L2 controls OpenCV has no property for, e.g. exposure_dynamic_framerate=0,
        which stops the camera dropping to 15 fps in dim light."""
        if not self.v4l2_controls:
            return
        arg = ",".join(f"{k}={v}" for k, v in self.v4l2_controls.items())
        try:
            r = subprocess.run(["v4l2-ctl", "-d", str(self.device), "-c", arg],
                               capture_output=True, text=True, timeout=3)
        except (OSError, subprocess.SubprocessError) as exc:
            log.warning("could not set camera controls %s: %s", arg, exc)
            return
        if r.returncode != 0:
            log.warning("could not set camera controls %s: %s", arg, r.stderr.strip())
        else:
            log.info("camera controls set: %s", arg)

    def _run(self) -> None:
        seq, failures = 0, 0
        while not self._stop.is_set():
            ok, img = self._cap.read()
            t = time.monotonic()
            if not ok:
                failures += 1
                if failures >= 30:
                    self.error = f"camera {self.device} stopped delivering frames"
                    log.error(self.error)
                    with self._cond:
                        self._cond.notify_all()
                    return
                time.sleep(0.01)
                continue
            failures = 0
            seq += 1
            with self._cond:
                self._latest = Frame(img, t, seq)
                self._cond.notify_all()

    def get(self, after_seq: int = 0, timeout: float = 1.0) -> Frame | None:
        """Newest frame with seq > after_seq, waiting up to `timeout`. None on timeout or error."""
        with self._cond:
            self._cond.wait_for(
                lambda: self.error is not None or (self._latest is not None and self._latest.seq > after_seq),
                timeout)
            f = self._latest
        return f if f is not None and f.seq > after_seq else None

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        with self._cond:
            self._latest = None  # drop the last frame from memory

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
