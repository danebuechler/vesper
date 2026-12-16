"""What Vesper sees of the screen, and where its mouse goes.

look() takes a screenshot (through the desktop portal: the whole desktop, in the same
coordinates as the virtual pointer), crops it to one monitor or a zoomed area, scales it
to a size the model handles well and draws a coordinate ruler on it. The model then gives
positions in that picture's pixels, and to_desktop() turns them back into pointer
coordinates. Every new look replaces the mapping, so coordinates always refer to the
most recent picture.
"""
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import control

MAX_SIDE = 1280         # longest side sent to the model
MAX_PIXELS = 1_050_000  # stay under the size at which the model's API would rescale it


@dataclass
class Monitor:
    name: str
    x: int
    y: int
    w: int
    h: int
    primary: bool


def monitors() -> list[Monitor]:
    try:
        out = subprocess.run(["xrandr", "--listmonitors"], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    mons = []
    for line in out.splitlines():
        m = re.search(r"\s(\+?\*?)(\S+)\s+(\d+)/\d+x(\d+)/\d+\+(-?\d+)\+(-?\d+)\s+(\S+)\s*$", line)
        if m:
            mons.append(Monitor(m[7], int(m[5]), int(m[6]), int(m[3]), int(m[4]), "*" in m[1]))
    return mons


@dataclass
class View:
    """The last picture: desktop area (x, y, w, h) shown at `scale` picture pixels per desktop pixel."""
    x: float
    y: float
    w: float
    h: float
    scale: float
    iw: int
    ih: int


class Screen:
    def __init__(self, exclude: str | None = None):
        self.view: View | None = None
        self.exclude = exclude  # Vesper's own monitor: "main" never means that one

    def describe(self) -> str:
        mons = monitors()
        parts = []
        for m in mons:
            role = "main" if self._main(mons) is m else "side"
            parts.append(f"{m.name} ({role}, {m.w}x{m.h}{', where Vesper itself is shown' if m.name == self.exclude else ''})")
        return "Monitors: " + ", ".join(parts) if parts else ""

    def _main(self, mons: list[Monitor]) -> Monitor | None:
        if not mons:
            return None
        others = [m for m in mons if m.name != self.exclude] or mons
        return next((m for m in others if m.primary), others[0])

    def _area(self, which: str) -> tuple[float, float, float, float] | None:
        mons = monitors()
        which = (which or "main").strip()
        if which == "all" or not mons:
            return None
        if which == "main":
            m = self._main(mons)
        elif which == "side":
            main = self._main(mons)
            m = next((x for x in mons if x is not main), main)
        else:
            m = next((x for x in mons if x.name.lower() == which.lower()), None) or self._main(mons)
        return (m.x, m.y, m.w, m.h) if m else None

    def look(self, which: str = "main", zoom: dict | None = None) -> tuple[bytes | None, str]:
        path = control.screenshot()
        if path is None:
            return None, "The screenshot was refused or timed out."
        try:
            full = cv2.imread(str(path))
        finally:
            Path(path).unlink(missing_ok=True)
        if full is None:
            return None, "Couldn't read the screenshot."
        H, W = full.shape[:2]

        if zoom and self.view:
            # A region of the previous picture, in that picture's pixels.
            v = self.view
            zx, zy = float(zoom.get("x", 0)), float(zoom.get("y", 0))
            zw, zh = float(zoom.get("width", v.iw / 2)), float(zoom.get("height", v.ih / 2))
            area = (v.x + zx / v.scale, v.y + zy / v.scale, zw / v.scale, zh / v.scale)
        else:
            area = self._area(which) or (0, 0, W, H)
        x, y, w, h = area
        x, y = max(0, int(x)), max(0, int(y))
        if x >= W or y >= H or not full[y:y + int(h), x:x + int(w)].any():
            return None, ("That screen isn't shared with Vesper. To change which screens it may see, delete "
                          "~/.config/vesper/screencast_token and GNOME will ask again.")
        w, h = max(8, min(int(w), W - x)), max(8, min(int(h), H - y))
        crop = full[y:y + h, x:x + w]

        scale = min(MAX_SIDE / max(w, h), (MAX_PIXELS / (w * h)) ** 0.5, 3.0)
        iw, ih = max(1, round(w * scale)), max(1, round(h * scale))
        img = cv2.resize(crop, (iw, ih), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        self.view = View(x, y, w, h, scale, iw, ih)
        _ruler(img)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        what = "a zoomed-in area" if zoom else ("the whole desktop" if which == "all" else f"the {which} monitor")
        return (jpg.tobytes() if ok else None), (
            f"Screenshot of {what}, {iw}x{ih} pixels. The ruler marks every 100 pixels. Give positions for "
            f"click, move_mouse, drag and scroll in this picture's pixels (x from the left, y from the top); "
            f"they stay valid until the next look_at_screen.")

    def to_desktop(self, x: float, y: float) -> tuple[float, float]:
        if not self.view:
            raise RuntimeError("Look at the screen first (look_at_screen), then give positions in that picture.")
        v = self.view
        if not (0 <= x <= v.iw and 0 <= y <= v.ih):
            raise ValueError(f"({x:.0f}, {y:.0f}) is outside the last picture ({v.iw}x{v.ih}).")
        return v.x + x / v.scale, v.y + y / v.scale


def _ruler(img: np.ndarray) -> None:
    """Faint grid every 100 px with labels along the top and left edges."""
    h, w = img.shape[:2]
    overlay = img.copy()
    for gx in range(100, w, 100):
        cv2.line(overlay, (gx, 0), (gx, h), (255, 0, 255), 1)
    for gy in range(100, h, 100):
        cv2.line(overlay, (0, gy), (w, gy), (255, 0, 255), 1)
    cv2.addWeighted(overlay, 0.22, img, 0.78, 0, img)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for gx in range(100, w, 100):
        _label(img, str(gx), (gx + 3, 14), font)
    for gy in range(100, h, 100):
        _label(img, str(gy), (3, gy - 4), font)


def _label(img, text, org, font):
    cv2.putText(img, text, org, font, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, font, 0.42, (255, 120, 255), 1, cv2.LINE_AA)
