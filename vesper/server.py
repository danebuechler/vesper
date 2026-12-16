"""Vesper's local server: camera + hand tracking loop, the HUD page, and its API.

Listens on 127.0.0.1 only. Every POST needs the per-launch token embedded in the
page (a custom header, so other websites can't call it from your browser), and the
Host header must be localhost (blocks DNS rebinding).
"""
from __future__ import annotations

import base64
import json
import logging
import queue
import re
import secrets
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

from . import control
from .brain import Brain, KEY_FILE, load_key
from .camera import Camera, CameraError
from .claude_brain import ClaudeBrain
from .gestures import Gestures, pose_of
from .tracker import HandTracker, TrackerError
from .tts import Speaker

log = logging.getLogger("vesper.server")

ROOT = Path(__file__).resolve().parent.parent
WEB = Path(__file__).resolve().parent / "web"


class Bus:
    """Server-sent events fan-out."""

    def __init__(self):
        self._subs: list[queue.Queue] = []
        self._lock = threading.Lock()

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=400)
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q) -> None:
        with self._lock:
            if q in self._subs:
                self._subs.remove(q)

    def emit(self, kind: str, data: dict) -> None:
        msg = f"event: {kind}\ndata: {json.dumps(data)}\n\n".encode()
        with self._lock:
            for q in self._subs:
                try:
                    q.put_nowait(msg)
                except queue.Full:
                    pass  # slow client: drop


class HandCursor:
    """Hand mouse: the index fingertip moves the cursor over an active box in the camera
    view; thumb-to-index pinch holds the left button. Fist = clutch (cursor stays)."""

    BOX = (0.22, 0.18, 0.78, 0.72)  # x0, y0, x1, y1 of the camera view mapped to the screen

    def __init__(self, inp: control.Input):
        self.inp = inp
        self.on = False
        self._pos = None
        self._down = False
        self._pinch_frames = 0

    def set(self, on: bool) -> None:
        self.on = on and not self.inp.error
        if not self.on:
            self._release()
        self._pos = None

    def _release(self):
        if self._down:
            try:
                self.inp.button("left", False)
            except RuntimeError:
                pass
            self._down = False

    def update(self, lm) -> None:
        if not self.on:
            return
        if lm is None:
            self._release()
            self._pos = None
            return
        p = pose_of(lm)
        pinching = p.pinch < (0.42 if self._down else 0.30)
        self._pinch_frames = self._pinch_frames + 1 if pinching != self._down else 0
        if self._pinch_frames >= 2:  # debounce
            self._down = pinching
            self._pinch_frames = 0
            self.inp.button("left", self._down)
        if p.name == "fist":
            self._pos = None
            return
        near_pinch = p.pinch < 0.55 and not self._down  # freeze while a click forms
        x0, y0, x1, y1 = self.BOX
        tx = (lm[8][0] - x0) / (x1 - x0) * self.inp.width
        ty = (lm[8][1] - y0) / (y1 - y0) * self.inp.height
        if self._pos is None:
            self._pos = (tx, ty)
        elif not near_pinch:
            dx, dy = tx - self._pos[0], ty - self._pos[1]
            dist = (dx * dx + dy * dy) ** 0.5
            if dist < 4:  # dead zone
                return
            a = min(0.85, 0.18 + dist / 400)  # faster moves follow more closely
            self._pos = (self._pos[0] + dx * a, self._pos[1] + dy * a)
        self.inp.move(*self._pos)


class Vesper:
    def __init__(self, camera_device="/dev/video0", model=None, effort=None, backend="claude", port=8765,
                 voice=None):
        self.bus = Bus()
        self.token = secrets.token_urlsafe(24)
        self.inp = control.Input()
        if self.inp.error:
            log.warning("computer control is off: %s", self.inp.error)
        self.cursor = HandCursor(self.inp)
        self.speaker = Speaker(lambda on: self.bus.emit("speaking", {"on": on}), voice)
        self.speaker.on_level = lambda env, fps: self.bus.emit("voicelevel", {"env": env, "fps": fps})
        self._approvals: dict[str, list] = {}
        kw = {"model": model} if model else {}
        if effort:
            kw["effort"] = effort
        # The OpenRouter Brain also runs tools for the Claude backend (via POST /tool).
        self.tools = Brain(self._brain_emit, self.inp, self._approve, self._screenshot_jpeg,
                           **(kw if backend == "openrouter" else {}))
        self.backend = backend
        # "main" screen for Vesper's eyes is never the portrait monitor it lives on.
        from .screen import monitors
        mons = monitors()
        if len(mons) > 1:
            own = next((m for m in mons if m.h > m.w), None)
            self.tools.screen.exclude = own.name if own else None
        if backend == "claude":
            self.brain = ClaudeBrain(self._brain_emit, f"http://127.0.0.1:{port}", self.token,
                                     model or "haiku", effort)
        else:
            self.brain = self.tools
        self.camera_device = camera_device
        self.camera_error: str | None = None
        self._frame = None          # latest mirrored BGR frame
        self._jpeg = None           # ...and its JPEG for the stream
        self._frame_cond = threading.Condition()
        self._stop = threading.Event()
        self.gestures = Gestures()

    def _brain_emit(self, kind: str, data: dict) -> None:
        if kind == "thinking":
            self.speaker.stop()
        elif kind == "token":
            self.speaker.feed(data.get("text", ""))
        elif kind == "tool":
            self.speaker.flush()  # say what it had so far before acting
        elif kind == "done":
            if data.get("cancelled"):
                self.speaker.stop()
            else:
                self.speaker.flush()
        self.bus.emit(kind, data)

    # ---------------------------------------------------------------- vision loop

    def start(self) -> None:
        threading.Thread(target=self._vision, name="vision", daemon=True).start()
        if hasattr(self.brain, "warm"):
            self.brain.warm()

    def _vision(self) -> None:
        try:
            cam = Camera(self.camera_device, 640, 480, 30, "MJPG",
                         v4l2_controls={"exposure_dynamic_framerate": 0}).start()
            tracker = HandTracker(ROOT / "models" / "hand_landmarker.task", num_hands=2)
        except (CameraError, TrackerError) as exc:
            self.camera_error = str(exc)
            log.error("%s", exc)
            self.bus.emit("status", {"text": f"Camera unavailable: {exc}"})
            return
        seq, last_hands_emit = 0, 0.0
        try:
            while not self._stop.is_set():
                f = cam.get(seq, timeout=1.0)
                if f is None:
                    if cam.error:
                        self.camera_error = cam.error
                        self.bus.emit("status", {"text": cam.error})
                        return
                    continue
                seq = f.seq
                img = cv2.flip(f.image, 1)  # mirror, so the HUD acts like a mirror
                hands = [h.landmarks for h in tracker.process_all(img, f.t)]
                out = self.gestures.update(hands, f.t)
                pointer = min(hands, key=lambda h: -h[0][0]) if hands else None  # user's right hand
                try:
                    self.cursor.update(pointer)
                except RuntimeError as exc:
                    self.cursor.set(False)
                    self.bus.emit("status", {"text": str(exc)})
                ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 72])
                with self._frame_cond:
                    self._frame, self._jpeg = img, jpg.tobytes() if ok else self._jpeg
                    self._frame_cond.notify_all()
                for ev in out.events:
                    if ev["type"] == "point" and self.cursor.on:
                        continue  # in cursor mode pointing moves the mouse instead
                    if ev["type"] == "stop":
                        self.halt()
                    self.bus.emit("gesture", ev)
                if f.t - last_hands_emit >= 1 / 20:
                    last_hands_emit = f.t
                    self.bus.emit("hands", {"hands": out.hands, "box": out.frame_box,
                                            "progress": out.progress, "cursor": self.cursor.on})
        finally:
            self.cursor.set(False)
            cam.stop()
            tracker.close()

    def latest_frame(self, wait=1.0):
        with self._frame_cond:
            if self._frame is None:
                self._frame_cond.wait(wait)
            return None if self._frame is None else self._frame.copy()

    # ---------------------------------------------------------------- images for the model

    @staticmethod
    def _encode(img, max_w=768, q=82) -> bytes:
        h, w = img.shape[:2]
        if w > max_w:
            img = cv2.resize(img, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()

    @staticmethod
    def _crop(img, x0, y0, x1, y1, out=512):
        h, w = img.shape[:2]
        x0, x1 = int(max(0, x0 * w)), int(min(w, x1 * w))
        y0, y1 = int(max(0, y0 * h)), int(min(h, y1 * h))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        c = img[y0:y1, x0:x1]
        s = out / max(c.shape[:2])
        return cv2.resize(c, (int(c.shape[1] * s), int(c.shape[0] * s)), interpolation=cv2.INTER_CUBIC)

    def camera_images(self, focus=None, box=None) -> list[bytes]:
        img = self.latest_frame()
        if img is None:
            return []
        if focus:
            fx, fy = focus
            # Look a little beyond the fingertip, where the finger points.
            shown = img.copy()
            h, w = img.shape[:2]
            cx, cy = int(fx * w), int(fy * h)
            cv2.circle(shown, (cx, cy), 18, (255, 255, 0), 2)
            cv2.line(shown, (cx - 30, cy), (cx + 30, cy), (255, 255, 0), 2)
            cv2.line(shown, (cx, cy - 30), (cx, cy + 30), (255, 255, 0), 2)
            r = 0.17
            crop = self._crop(img, fx - r, fy - r * 1.6, fx + r, fy + r * 0.6)
            return [self._encode(shown)] + ([self._encode(crop, 512)] if crop is not None else [])
        if box:
            crop = self._crop(img, *box)
            shown = img.copy()
            h, w = img.shape[:2]
            cv2.rectangle(shown, (int(box[0] * w), int(box[1] * h)), (int(box[2] * w), int(box[3] * h)),
                          (255, 255, 0), 2)
            return [self._encode(shown)] + ([self._encode(crop, 640)] if crop is not None else [])
        return [self._encode(img, 640)]

    def _screenshot_jpeg(self) -> bytes | None:
        p = control.screenshot()
        if p is None:
            return None
        try:
            img = cv2.imread(str(p))
            return None if img is None else self._encode(img, 1600, 80)
        finally:
            try:
                p.unlink()
            except OSError:
                pass

    # ---------------------------------------------------------------- approvals

    @staticmethod
    def _spoken_command(cmd: str) -> str:
        if len(cmd) <= 60 and re.fullmatch(r"[\w ./~:=-]+", cmd):
            return f"Can I run {cmd.replace('-', ' ')}?"
        return "Can I run the command on screen?"

    _SPOKEN_ACTIONS = {"create_event": "add that event to your calendar", "update_event": "change that calendar event",
                       "delete_event": "delete that calendar event", "respond_to_event": "send that RSVP",
                       "send_message": "send that email", "reply": "send that reply", "forward": "forward that email",
                       "create_draft": "save that email draft", "update_draft": "update that draft",
                       "trash_message": "move that email to the trash", "trash_thread": "move that thread to the trash",
                       "save_to_library": "save that to your Spotify library", "generate_playlist": "make that playlist",
                       "remove_from_library": "remove that from your Spotify library"}

    def _spoken_action(self, tool: str) -> str:
        m = re.match(r"^mcp__(?:claude_ai_)?([^_].*?)(?:_[0-9a-f]{8})?__(.+)$", tool)
        service, action = (m.group(1).replace("_", " "), m.group(2)) if m else ("", tool)
        if service:
            action = re.sub(rf"^{re.escape(service.split()[0].lower())}[-_]", "", action)
        phrase = self._SPOKEN_ACTIONS.get(action) or (
            action.replace("_", " ").replace("-", " ") + (f" in {service}" if service else ""))
        return f"Should I {phrase}?"

    def _approve(self, cmd: str, spoken: str | None = None) -> bool:
        """Asks on screen and out loud; answered by the Allow/Deny buttons or by saying yes / no."""
        rid = uuid.uuid4().hex[:10]
        ev = threading.Event()
        self._approvals[rid] = [ev, False]
        question = (spoken or self._spoken_command(cmd)) + " Say yes or no."
        self.speaker.flush()          # finish what it was saying first
        self.speaker.say(question)
        self.bus.emit("approve", {"id": rid, "command": cmd, "question": question})
        control.notify("Vesper needs your OK", cmd)
        ev.wait(120)
        ok = self._approvals.pop(rid, [None, False])[1]
        self.bus.emit("approved", {"id": rid, "ok": ok})
        return ok

    def resolve_approval(self, rid: str, ok: bool) -> None:
        a = self._approvals.get(rid)
        if a:
            a[1] = ok
            a[0].set()

    # ---------------------------------------------------------------- actions from the HUD

    def halt(self) -> None:
        """Stop everything Vesper is doing: talking, thinking, and using the mouse and keyboard."""
        self.tools.halted.set()
        self.brain.cancel()
        self.speaker.stop()
        self.inp.release_all()

    def ask(self, text: str, focus=None, box=None, camera=True) -> None:
        self.tools.halted.clear()
        images = self.camera_images(focus, box) if camera else []
        if focus:
            text += "\n(I'm pointing at something: it's at the crosshair in the first image; the second image is a close-up.)"
        elif box:
            text += "\n(I've framed something with my hands: the second image is the framed area.)"
        threading.Thread(target=self.brain.ask, args=(text, images), daemon=True).start()

    def run_tool(self, name: str, args: dict) -> dict:
        """For the Claude backend's MCP server: run one tool, show it in the screen."""
        self.bus.emit("tool", {"name": name, "args": args})
        try:
            text, img = self.tools.run_tool(name, args)
            err = False
        except Exception as exc:  # noqa: BLE001
            text, img, err = f"Failed: {exc}", None, True
        self.bus.emit("tool_result", {"name": name, "result": text[:500]})
        return {"text": text, "error": err, "image": base64.b64encode(img).decode() if img else None}

    # Connector tools (Google Calendar, Gmail, Drive, Spotify...) that only read: no prompt.
    READ_ONLY = re.compile(r"(^|__)(list|get|search|read|find|suggest|download|query|fetch)[a-z_]*$|"
                           r"get_currently_playing|notion-search|notion-fetch|whoami")

    def permission(self, tool: str, inp: dict) -> bool:
        if self.READ_ONLY.search(tool):
            return True
        short = re.sub(r"^mcp__(claude_ai_)?", "", tool).replace("__", ": ").replace("_", " ")
        detail = json.dumps(inp, ensure_ascii=False)
        return self._approve(f"{short}\n{detail[:1200]}", self._spoken_action(tool))

    def state(self) -> dict:
        return {"has_key": self.backend != "openrouter" or load_key() is not None, "backend": self.backend, "key_file": str(KEY_FILE),
                "camera_error": self.camera_error, "control_error": self.inp.error,
                "cursor": self.cursor.on, "busy": self.brain.busy,
                "tts": self.speaker.available, "voice": self.speaker.enabled, "model": self.brain.model}

    def stop(self) -> None:
        self._stop.set()
        self.brain.cancel()
        self.speaker.stop()
        for rid in list(self._approvals):
            self.resolve_approval(rid, False)
        self.cursor.set(False)
        if hasattr(self.brain, "close"):
            self.brain.close()
        self.inp.close()


def make_handler(v: Vesper, port: int):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            log.debug(fmt, *args)

        def _host_ok(self) -> bool:
            if self.headers.get("Host") not in allowed_hosts:
                self.send_error(403)
                return False
            return True

        def _send(self, code: int, body: bytes, ctype="application/json", extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, val in (extra or {}).items():
                self.send_header(k, val)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self._host_ok():
                return
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                html = (WEB / "index.html").read_text().replace("__TOKEN__", v.token)
                self._send(200, html.encode(), "text/html; charset=utf-8",
                           {"Content-Security-Policy": "default-src 'self'; img-src 'self' data:; "
                            "style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; "
                            "font-src 'self' data:; connect-src 'self'"})
            elif re.fullmatch(r"/static/[\w.-]+\.js", path) and (WEB / path.lstrip("/")).is_file():
                self._send(200, (WEB / path.lstrip("/")).read_bytes(), "text/javascript; charset=utf-8")
            elif re.fullmatch(r"/static/fonts/[\w.-]+\.woff2", path) and (WEB / path.lstrip("/")).is_file():
                self._send(200, (WEB / path.lstrip("/")).read_bytes(), "font/woff2")
            elif path == "/state":
                self._send(200, json.dumps(v.state()).encode())
            elif path == "/stream.mjpg":
                self._mjpeg()
            elif path == "/events":
                self._events()
            else:
                self.send_error(404)

        def _mjpeg(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = None
            try:
                while not v._stop.is_set():
                    with v._frame_cond:
                        v._frame_cond.wait(1.0)
                        jpg = v._jpeg
                    if jpg is None or jpg is last:
                        continue
                    last = jpg
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _events(self):
            q = v.bus.subscribe()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(f"event: state\ndata: {json.dumps(v.state())}\n\n".encode())
                self.wfile.flush()
                while not v._stop.is_set():
                    try:
                        msg = q.get(timeout=15)
                    except queue.Empty:
                        msg = b": ping\n\n"
                    self.wfile.write(msg)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                v.bus.unsubscribe(q)

        def do_POST(self):
            if not self._host_ok():
                return
            if not secrets.compare_digest(self.headers.get("X-Vesper-Token", ""), v.token):
                self.send_error(403)
                return
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(min(n, 1 << 20)) or b"{}")
            except json.JSONDecodeError:
                self.send_error(400)
                return
            path = self.path
            if path == "/ask":
                text = str(body.get("text") or "").strip()[:4000]
                if not text:
                    return self._send(400, b'{"error":"empty"}')
                focus = body.get("focus")
                box = body.get("box")
                v.ask(text, (float(focus["x"]), float(focus["y"])) if focus else None,
                      [float(b) for b in box][:4] if box else None, bool(body.get("camera", True)))
            elif path == "/permission":
                ok = v.permission(str(body.get("tool", "")), body.get("input") or {})
                return self._send(200, json.dumps({"allow": ok}).encode())
            elif path == "/tool":
                res = v.run_tool(str(body.get("name", "")), body.get("args") or {})
                return self._send(200, json.dumps(res).encode())
            elif path == "/cancel":
                v.halt()
            elif path == "/hush":
                v.speaker.stop()
            elif path == "/voice":
                v.speaker.enabled = bool(body.get("on"))
                if not v.speaker.enabled:
                    v.speaker.stop()
            elif path == "/reset":
                v.brain.reset()
            elif path == "/approve":
                v.resolve_approval(str(body.get("id")), bool(body.get("ok")))
            elif path == "/cursor":
                v.cursor.set(bool(body.get("on")))
                v.bus.emit("state", v.state())
            else:
                return self.send_error(404)
            self._send(200, b'{"ok":true}')

    return H


def _pick_screen(choice: str) -> tuple[int, int, int, int] | None:
    """Where to put the window. "auto": a portrait monitor if there is one; "main": leave it to the
    desktop; or a monitor name such as HDMI-1."""
    import re
    import subprocess
    if choice in ("main", "none", ""):
        return None
    try:
        out = subprocess.run(["xrandr", "--listmonitors"], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    mons = []
    for line in out.splitlines():
        m = re.search(r"(\d+)/\d+x(\d+)/\d+\+(-?\d+)\+(-?\d+)\s+(\S+)\s*$", line)
        if m:
            w, h, x, y, name = int(m[1]), int(m[2]), int(m[3]), int(m[4]), m[5]
            mons.append((name, x, y, w, h))
    for name, x, y, w, h in mons:
        if (choice == "auto" and h > w) or choice == name:
            return x, y, w, h
    return None


CHROME_PROFILE = Path.home() / ".config/vesper/chrome"


def _open_window(url: str, screen: str, httpd=None) -> None:
    """Open the screen as its own app window: Chrome (it has the Web Speech API for voice input)
    with Vesper's own profile and window class, so the dock shows it as Vesper, not as Chrome.
    With httpd, closing the window stops Vesper."""
    import shutil
    import subprocess
    chrome = shutil.which("google-chrome") or shutil.which("google-chrome-stable")
    if not chrome:
        subprocess.Popen(["xdg-open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return
    # A window left over from an earlier run would swallow this launch.
    subprocess.run(["pkill", "-f", f"[u]ser-data-dir={CHROME_PROFILE}"], check=False)
    time.sleep(0.5)
    # X11 (XWayland) so GNOME honours the window class and lets place_window move it.
    cmd = [chrome, f"--user-data-dir={CHROME_PROFILE}", "--ozone-platform=x11", "--class=Vesper",
           "--no-first-run", "--no-default-browser-check", f"--app={url}"]
    geo = _pick_screen(screen)
    if geo:
        x, y, w, h = geo
        cmd[1:1] = [f"--window-position={x},{y}", f"--window-size={w},{h}"]
        log.info("opening on the %dx%d screen at %d,%d", w, h, x, y)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    if geo:
        from .place_window import place
        threading.Thread(target=lambda: place(*geo) or log.warning("couldn't move the window to that screen"),
                         daemon=True).start()
    if httpd is not None:
        def watch():
            started = time.time()
            proc.wait()
            if time.time() - started > 5:
                log.info("window closed; stopping Vesper")
                httpd.shutdown()
            else:
                log.warning("Chrome exited right away; Vesper keeps running at %s", url)
        threading.Thread(target=watch, daemon=True).start()


def serve(port=8765, camera_device="/dev/video0", model=None, open_browser=True, effort=None,
          backend="claude", voice=None, screen="auto", quit_with_window=False) -> None:
    # Take the port first, so a second copy stops before it grabs the camera or starts Claude.
    httpd = ThreadingHTTPServer(("127.0.0.1", port), BaseHTTPRequestHandler, bind_and_activate=False)
    try:
        httpd.server_bind()
        httpd.server_activate()
    except OSError:
        httpd.server_close()
        log.error("Vesper is already running on port %d. Stop that copy first (Ctrl+C in its terminal, "
                  "or: pkill -f 'python -m vesper'), or use --port to run another.", port)
        raise SystemExit(1)
    v = Vesper(camera_device, model, effort, backend, port, voice)
    log.info("model %s%s", v.brain.model, f" (effort {effort})" if effort else "")
    httpd.RequestHandlerClass = make_handler(v, port)
    httpd.daemon_threads = True
    v.start()
    url = f"http://localhost:{port}/"
    log.info("Vesper is up at %s", url)
    if backend == "openrouter" and not load_key():
        log.warning("no OpenRouter key yet: put it in %s (chmod 600) or set OPENROUTER_API_KEY", KEY_FILE)
    if open_browser:
        _open_window(url, screen, httpd if quit_with_window else None)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        v.stop()
        httpd.server_close()


