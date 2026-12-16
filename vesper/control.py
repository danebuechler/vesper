"""Computer control: a virtual keyboard + absolute pointer through /dev/uinput (works on
Wayland), plus app launching, URLs, shell commands and screenshots.

Typing assumes a US keyboard layout.
"""
from __future__ import annotations

import configparser
import logging
import os
import re
import shlex
import subprocess
import time
from pathlib import Path

log = logging.getLogger("vesper.control")

HERE = Path(__file__).resolve().parent

# character -> (key name, shift)
_SHIFTED = {'!': '1', '@': '2', '#': '3', '$': '4', '%': '5', '^': '6', '&': '7', '*': '8', '(': '9',
            ')': '0', '_': 'minus', '+': 'equal', '{': 'leftbrace', '}': 'rightbrace', '|': 'backslash',
            ':': 'semicolon', '"': 'apostrophe', '<': 'comma', '>': 'dot', '?': 'slash', '~': 'grave'}
_PLAIN = {' ': 'space', '\n': 'enter', '\t': 'tab', '-': 'minus', '=': 'equal', '[': 'leftbrace',
          ']': 'rightbrace', '\\': 'backslash', ';': 'semicolon', "'": 'apostrophe', ',': 'comma',
          '.': 'dot', '/': 'slash', '`': 'grave'}
_ALIASES = {'ctrl': 'leftctrl', 'control': 'leftctrl', 'alt': 'leftalt', 'shift': 'leftshift',
            'super': 'leftmeta', 'win': 'leftmeta', 'meta': 'leftmeta', 'cmd': 'leftmeta',
            'return': 'enter', 'esc': 'esc', 'escape': 'esc', 'del': 'delete', 'pgup': 'pageup',
            'pgdn': 'pagedown', 'arrowup': 'up', 'arrowdown': 'down', 'arrowleft': 'left',
            'arrowright': 'right', 'plus': 'equal', 'volumeup': 'volumeup', 'volumedown': 'volumedown',
            'mute': 'mute', 'playpause': 'playpause', 'next': 'nextsong', 'previous': 'previoussong'}


def screen_size() -> tuple[int, int]:
    try:
        out = subprocess.run(["xrandr", "--current"], capture_output=True, text=True, timeout=2).stdout
        m = re.search(r"current (\d+) x (\d+)", out)
        if m:
            return int(m.group(1)), int(m.group(2))
    except (OSError, subprocess.SubprocessError):
        pass
    return 1920, 1080


class Input:
    """Virtual keyboard and absolute pointer. Every method is safe to call if uinput failed
    (it raises a RuntimeError with the reason)."""

    def __init__(self):
        self.error: str | None = None
        self.width, self.height = screen_size()
        try:
            from evdev import AbsInfo, UInput, ecodes as e
        except ImportError as exc:
            self.error = f"python-evdev missing: {exc}"
            return
        self._e = e
        keys = [v for k, v in e.ecodes.items() if k.startswith("KEY_") and isinstance(v, int) and v < 0x2ff]
        try:
            self._kb = UInput({e.EV_KEY: sorted(set(keys))}, name="vesper virtual keyboard")
            self._ptr = UInput({
                e.EV_KEY: [e.BTN_LEFT, e.BTN_RIGHT, e.BTN_MIDDLE],
                e.EV_REL: [e.REL_WHEEL, e.REL_HWHEEL],
                e.EV_ABS: [(e.ABS_X, AbsInfo(0, 0, self.width - 1, 0, 0, 0)),
                           (e.ABS_Y, AbsInfo(0, 0, self.height - 1, 0, 0, 0))],
            }, name="vesper virtual pointer")
        except (PermissionError, OSError) as exc:
            self.error = (f"no write access to /dev/uinput ({exc}). Add yourself to the input group: "
                          "sudo usermod -aG input $USER, then log out and in.")
            return
        self.cursor = (self.width // 2, self.height // 2)
        time.sleep(0.3)  # let the compositor pick up the new devices

    def _check(self):
        if self.error:
            raise RuntimeError(self.error)

    def _code(self, name: str) -> int:
        n = _ALIASES.get(name.lower().strip(), name.lower().strip())
        code = self._e.ecodes.get("KEY_" + n.upper())
        if code is None:
            raise ValueError(f"unknown key {name!r}")
        return code

    def _tap(self, codes: list[int], delay=0.012):
        for c in codes:
            self._kb.write(self._e.EV_KEY, c, 1)
            self._kb.syn()
        time.sleep(delay)
        for c in reversed(codes):
            self._kb.write(self._e.EV_KEY, c, 0)
            self._kb.syn()
        time.sleep(delay)

    def press_keys(self, combo: str) -> None:
        """'ctrl+t', 'super', 'alt+f4', 'enter'. Several combos separated by spaces run in order."""
        self._check()
        for part in combo.split():
            self._tap([self._code(k) for k in part.split("+") if k])

    def type_text(self, text: str) -> None:
        self._check()
        shift = self._code("shift")
        for ch in text:
            if ch.isalpha() and ch.isascii():
                codes = [self._code(ch)]
                if ch.isupper():
                    codes = [shift] + codes
            elif ch.isdigit():
                codes = [self._code(ch)]
            elif ch in _PLAIN:
                codes = [self._code(_PLAIN[ch])]
            elif ch in _SHIFTED:
                codes = [shift, self._code(_SHIFTED[ch])]
            else:
                continue  # non-ASCII: skipped (would need the compositor's unicode input)
            self._tap(codes, 0.006)

    def move(self, x: float, y: float) -> None:
        self._check()
        x = int(min(max(x, 0), self.width - 1))
        y = int(min(max(y, 0), self.height - 1))
        e = self._e
        self._ptr.write(e.EV_ABS, e.ABS_X, x)
        self._ptr.write(e.EV_ABS, e.ABS_Y, y)
        self._ptr.syn()
        self.cursor = (x, y)

    def glide(self, x: float, y: float, steps: int = 18, duration: float = 0.25) -> None:
        """Move there smoothly, so you can see where it's going."""
        self._check()
        x0, y0 = self.cursor
        for i in range(1, steps + 1):
            t = i / steps
            t = t * t * (3 - 2 * t)  # ease in and out
            self.move(x0 + (x - x0) * t, y0 + (y - y0) * t)
            time.sleep(duration / steps)

    def button(self, which: str = "left", down: bool | None = None) -> None:
        """down=None clicks; True/False presses/releases."""
        self._check()
        e = self._e
        code = {"left": e.BTN_LEFT, "right": e.BTN_RIGHT, "middle": e.BTN_MIDDLE}[which]
        for v in ([1, 0] if down is None else [1 if down else 0]):
            self._ptr.write(e.EV_KEY, code, v)
            self._ptr.syn()
            if down is None:
                time.sleep(0.03)

    def scroll(self, direction: str, amount: int = 3) -> None:
        self._check()
        e = self._e
        axis, sign = {"up": (e.REL_WHEEL, 1), "down": (e.REL_WHEEL, -1),
                      "left": (e.REL_HWHEEL, -1), "right": (e.REL_HWHEEL, 1)}[direction]
        for _ in range(max(1, min(int(amount), 30))):
            self._ptr.write(e.EV_REL, axis, sign)
            self._ptr.syn()
            time.sleep(0.02)

    def release_all(self) -> None:
        if self.error:
            return
        for b in ("left", "right", "middle"):
            try:
                self.button(b, False)
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        if not self.error:
            self.release_all()
            self._kb.close()
            self._ptr.close()


# ---------------------------------------------------------------- apps, urls, shell

def _desktop_dirs() -> list[Path]:
    data = [os.path.expanduser("~/.local/share")] + os.environ.get(
        "XDG_DATA_DIRS", "/usr/local/share:/usr/share").split(":")
    data += ["/var/lib/flatpak/exports/share", os.path.expanduser("~/.local/share/flatpak/exports/share"),
             "/var/lib/snapd/desktop"]
    return [Path(d) / "applications" for d in data]


def list_apps() -> dict[str, Path]:
    apps: dict[str, Path] = {}
    for d in _desktop_dirs():
        if not d.is_dir():
            continue
        for f in d.glob("*.desktop"):
            cp = configparser.ConfigParser(interpolation=None, strict=False)
            try:
                cp.read(f, encoding="utf-8")
                s = cp["Desktop Entry"]
            except Exception:  # noqa: BLE001
                continue
            if s.get("NoDisplay", "false").lower() == "true" or s.get("Type") != "Application":
                continue
            apps.setdefault(s.get("Name", f.stem), f)
    return apps


_APP_ALIASES = {"chrome": "google chrome", "browser": "google chrome", "files": "files",
                "file manager": "files", "terminal": "terminal", "settings": "settings",
                "calculator": "calculator", "text editor": "text editor"}


def _match_app(apps: dict[str, Path], q: str) -> str | None:
    """Best app for a spoken name. Names beat file names: web apps installed from Chrome
    (Instagram, YouTube...) have desktop files called chrome-<id>-Default.desktop, so a
    file-name match on "chrome" must never win over the real Google Chrome."""
    q = _APP_ALIASES.get(q, q)
    names = list(apps)
    low = {n: n.lower() for n in names}
    for test in (lambda n: low[n] == q,
                 lambda n: low[n].startswith(q),
                 lambda n: re.search(rf"\b{re.escape(q)}\b", low[n]) is not None,
                 lambda n: q in low[n]):
        hits = [n for n in names if test(n)]
        if hits:
            return min(hits, key=len)  # "Google Chrome" over "Google Chrome Canary"
    web_app = re.compile(r"^(chrome|brave|msedge|chromium)-[a-z]{32}-")
    hits = [n for n in names if q in apps[n].stem.lower() and not web_app.match(apps[n].stem)]
    return min(hits, key=len) if hits else None


def open_app(name: str) -> str:
    apps = list_apps()
    q = name.lower().strip()
    hit = _match_app(apps, q)
    if hit is None:
        return f"No app called {name!r}. Some installed apps: " + ", ".join(sorted(apps)[:40])
    return _launch(hit, apps[hit])


def _exec_line(desktop: Path) -> list[str] | None:
    """The [Desktop Entry] Exec command, with %f/%U-style field codes removed."""
    cp = configparser.ConfigParser(interpolation=None, strict=False)
    try:
        cp.read(desktop, encoding="utf-8")
        line = cp["Desktop Entry"].get("Exec", "")
    except Exception:  # noqa: BLE001
        return None
    try:
        argv = shlex.split(line)
    except ValueError:
        return None
    argv = [a for a in argv if not re.fullmatch(r"%[a-zA-Z]", a)]
    return [re.sub(r"%[a-zA-Z]", "", a) for a in argv] or None


def _launch(name: str, desktop: Path) -> str:
    """Run the app's own Exec command (gio launch on D-Bus apps like Files can start only
    the background service, without a window), and report it if it fails right away."""
    argv = _exec_line(desktop) or ["gio", "launch", str(desktop)]
    try:
        p = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                             start_new_session=True)
    except OSError as exc:
        return f"Couldn't start {name}: {exc}"
    try:
        code = p.wait(1.5)
    except subprocess.TimeoutExpired:
        return f"Opened {name}."  # still running: a normal app
    err = (p.stderr.read() or "").strip()
    if code != 0:
        return f"{name} failed to start (exit {code}): {err[-300:]}"
    return f"Opened {name}."  # handed off to an already-running instance


def open_url(url: str) -> str:
    if not re.match(r"^[a-z]+://", url):
        url = "https://" + url
    if not url.startswith(("http://", "https://")):
        return "Only http and https links can be opened."
    subprocess.Popen(["xdg-open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)
    return f"Opened {url}."


def run_command(cmd: str, timeout: float = 20.0) -> str:
    try:
        r = subprocess.run(["bash", "-lc", cmd], capture_output=True, text=True, timeout=timeout,
                           cwd=os.path.expanduser("~"))
    except subprocess.TimeoutExpired:
        return f"Timed out after {timeout:.0f}s."
    out = (r.stdout + ("\n" + r.stderr if r.stderr else "")).strip()
    if len(out) > 3000:
        out = out[:1500] + "\n...[cut]...\n" + out[-1400:]
    return f"exit code {r.returncode}\n{out}" if out else f"exit code {r.returncode} (no output)"


def screenshot(timeout_s: int = 30) -> Path | None:
    """PNG path of the whole desktop, or None if refused. Uses the ScreenCast portal (no flash, no
    sound; GNOME asks once which screens to share), and the Screenshot portal only if screen
    casting isn't available at all."""
    p = _screencast(max(timeout_s, 90))
    if p is not False:
        return p
    try:
        r = subprocess.run(["/usr/bin/python3", str(HERE / "screenshot_helper.py"), str(timeout_s)],
                           capture_output=True, text=True, timeout=timeout_s + 5)
    except (OSError, subprocess.SubprocessError):
        return None
    p = Path(r.stdout.strip()) if r.returncode == 0 else None
    return p if p and p.is_file() else None


def _screencast(timeout_s: int) -> Path | None | bool:
    """Path, None if the user refused, or False if screen casting can't work here."""
    import json
    import shutil
    import tempfile
    import cv2
    import numpy as np
    tmp = Path(tempfile.mkdtemp(prefix="vesper-shot-"))  # private (0700)
    try:
        try:
            r = subprocess.run(["/usr/bin/python3", str(HERE / "screencast_helper.py"), str(tmp), str(timeout_s)],
                               capture_output=True, text=True, timeout=timeout_s + 15)
        except (OSError, subprocess.SubprocessError):
            return False
        if r.returncode != 0:
            err = r.stderr.strip().splitlines()[-1:] or [""]
            log.warning("screen capture: %s", err[0])
            return None if any(w in err[0] for w in ("cancelled", "refused", "no screens")) else False
        frames = json.loads(r.stdout.strip().splitlines()[-1])["frames"]
        W = max(f["x"] + f["w"] for f in frames)
        H = max(f["y"] + f["h"] for f in frames)
        desk = np.zeros((H, W, 3), np.uint8)
        for f in frames:
            img = np.fromfile(f["file"], np.uint8).reshape(f["height"], f["width"], 3)
            if (f["width"], f["height"]) != (f["w"], f["h"]):
                img = cv2.resize(img, (f["w"], f["h"]), interpolation=cv2.INTER_AREA)
            desk[f["y"]:f["y"] + f["h"], f["x"]:f["x"] + f["w"]] = img
        out = Path(tempfile.mkstemp(prefix="vesper-desktop-", suffix=".png")[1])
        cv2.imwrite(str(out), desk)
        return out
    except Exception as exc:  # noqa: BLE001
        log.warning("screen capture failed: %s", exc)
        return False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def notify(title: str, body: str = "") -> None:
    try:
        subprocess.Popen(["notify-send", "-a", "Vesper", "-t", "4000", title, body],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


