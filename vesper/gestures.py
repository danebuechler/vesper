"""Hand poses and Vesper's gestures.

Pure logic: landmarks + time in, events out. Coordinates are normalised to the
(mirrored) image the user sees, so x grows to the user's right.

Gestures
  point (index up, others curled), held still   -> "point"  {x, y}   ask about what you point at
  both hands pinching (thumb-index), then let go -> "frame"  {x0,y0,x1,y1}  ask about the box
  open palm held                                 -> "listen"            start voice input
  fist held                                      -> "stop"              stop talking / cancel
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

WRIST, THUMB_TIP = 0, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_PIP, PINKY_TIP = 18, 20


@dataclass(frozen=True)
class Pose:
    extended: tuple[bool, bool, bool, bool, bool]  # thumb, index, middle, ring, pinky
    pinch: float          # thumb tip to index tip / hand size
    tip: tuple[float, float]
    pinch_point: tuple[float, float]
    name: str             # point | palm | fist | pinch | other


def pose_of(lm: np.ndarray, aspect: float = 4 / 3, pinch_on: float = 0.30) -> Pose:
    pts = np.asarray(lm, dtype=float)[:, :2].copy()
    pts[:, 0] *= aspect  # same unit on both axes

    def d(a, b):
        return float(np.linalg.norm(pts[a] - pts[b]))

    hand = max(d(WRIST, MIDDLE_MCP), 1e-6)

    def up(tip, pip):
        return d(tip, WRIST) > d(pip, WRIST) * 1.10

    ext = (d(THUMB_TIP, INDEX_MCP) / hand > 0.60, up(INDEX_TIP, INDEX_PIP), up(MIDDLE_TIP, MIDDLE_PIP),
           up(RING_TIP, RING_PIP), up(PINKY_TIP, PINKY_PIP))
    pinch = d(THUMB_TIP, INDEX_TIP) / hand
    if pinch < pinch_on and d(INDEX_TIP, WRIST) / hand > 0.95:
        name = "pinch"
    elif all(ext):
        name = "palm"
    elif not any(ext[1:]):
        name = "fist"
    elif ext[1] and not ext[2] and not ext[3] and not ext[4]:
        name = "point"
    else:
        name = "other"
    raw = np.asarray(lm, dtype=float)
    tip = (float(raw[INDEX_TIP, 0]), float(raw[INDEX_TIP, 1]))
    pp = (float((raw[THUMB_TIP, 0] + raw[INDEX_TIP, 0]) / 2), float((raw[THUMB_TIP, 1] + raw[INDEX_TIP, 1]) / 2))
    return Pose(ext, pinch, tip, pp, name)


@dataclass
class _Hold:
    """A pose that must be held (and, optionally, kept still) for `hold_s`; fires once per hold."""
    hold_s: float
    still: float | None = None
    since: float | None = None
    anchor: tuple[float, float] | None = None
    fired: bool = False

    def update(self, active: bool, t: float, pos=None) -> bool:
        if not active:
            self.since, self.anchor, self.fired = None, None, False
            return False
        if self.since is None or (self.still is not None and pos is not None and self.anchor is not None
                                  and math.dist(pos, self.anchor) > self.still):
            self.since, self.anchor = t, pos
            return False
        if not self.fired and t - self.since >= self.hold_s:
            self.fired = True
            return True
        return False

    def progress(self, t: float) -> float:
        if self.since is None or self.fired:
            return 0.0
        return min(1.0, (t - self.since) / self.hold_s)


@dataclass
class GestureOutput:
    events: list[dict] = field(default_factory=list)
    hands: list[dict] = field(default_factory=list)   # landmarks + pose per hand, for the HUD
    frame_box: tuple | None = None                     # live box while both hands pinch
    progress: dict = field(default_factory=dict)       # gesture -> 0..1 hold progress


class Gestures:
    def __init__(self, point_hold_s=1.2, palm_hold_s=0.9, fist_hold_s=0.7, frame_min_s=0.4,
                 still=0.035, cooldown_s=1.5):
        self.point = _Hold(point_hold_s, still)
        self.palm = _Hold(palm_hold_s)
        self.fist = _Hold(fist_hold_s)
        self.frame_min_s, self.cooldown_s = frame_min_s, cooldown_s
        self._frame_since: float | None = None
        self._frame_box = None
        self._last_fire = -1e9
        self._lost = 0

    def update(self, hands: list[np.ndarray], t: float) -> GestureOutput:
        out = GestureOutput()
        poses = [pose_of(h) for h in hands[:2]]
        for h, p in zip(hands, poses):
            out.hands.append({"lm": [[round(float(x), 4), round(float(y), 4)] for x, y, *_ in h],
                              "pose": p.name})
        cool = t - self._last_fire < self.cooldown_s

        # Two-hand frame: both pinching. Fires when either hand lets go.
        both = len(poses) == 2 and all(p.name == "pinch" for p in poses)
        if both:
            self._lost = 0
            (ax, ay), (bx, by) = poses[0].pinch_point, poses[1].pinch_point
            self._frame_box = (min(ax, bx), min(ay, by), max(ax, bx), max(ay, by))
            if self._frame_since is None:
                self._frame_since = t
            out.frame_box = self._frame_box
        elif self._frame_since is not None:
            self._lost += 1
            if self._lost >= 3:  # debounce: a pinch flickering for a frame shouldn't fire
                box, held = self._frame_box, t - self._frame_since
                self._frame_since, self._frame_box, self._lost = None, None, 0
                if box and held >= self.frame_min_s and box[2] - box[0] > 0.06 and box[3] - box[1] > 0.06:
                    out.events.append({"type": "frame", "box": [round(v, 4) for v in box]})
                    self._last_fire = t
            else:
                out.frame_box = self._frame_box
        framing = self._frame_since is not None

        # One-hand holds use the first hand showing that pose.
        pt = next((p for p in poses if p.name == "point"), None)
        palm = any(p.name == "palm" for p in poses)
        fist = any(p.name == "fist" for p in poses)
        if self.point.update(pt is not None and not framing, t, pt.tip if pt else None) and not cool:
            out.events.append({"type": "point", "x": round(pt.tip[0], 4), "y": round(pt.tip[1], 4)})
            self._last_fire = t
        if self.palm.update(palm and not framing, t) and not cool:
            out.events.append({"type": "listen"})
            self._last_fire = t
        if self.fist.update(fist and not framing, t):
            out.events.append({"type": "stop"})
        out.progress = {"point": self.point.progress(t), "palm": self.palm.progress(t),
                        "fist": self.fist.progress(t)}
        return out
