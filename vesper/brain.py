"""Vesper's brain: Gemma 4 31B on OpenRouter, with vision and tool calls.

Streams the reply, runs any tools the model asks for, feeds the results back, and
repeats (up to MAX_ROUNDS). Images are sent only with the current question; the
history keeps text so the free tier's context stays small.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from . import control

log = logging.getLogger("vesper.brain")

API = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "google/gemma-4-31b-it:free"
# Short names for --model.
ALIASES = {"gemma": "google/gemma-4-31b-it:free", "gemma-26b": "google/gemma-4-26b-a4b-it:free",
           "haiku": "anthropic/claude-haiku-5.5"}
# Tried in order when the one before it is rate-limited (the free pools fill up).
FALLBACKS = {"google/gemma-4-31b-it:free": ["google/gemma-4-26b-a4b-it:free"]}
KEY_FILE = Path(os.path.expanduser("~/.config/vesper/openrouter_key"))
MAX_ROUNDS = 8
HISTORY_TURNS = 12

SYSTEM = """You are Vesper, a calm, quick-witted AI assistant living on the user's Linux desktop \
(Ubuntu, GNOME on Wayland). You see the user through their webcam and you can control their computer \
with your tools.

How you talk: your replies are spoken aloud, so keep them short (one to three sentences unless asked \
for more), plain text, no markdown, no lists, no emoji. Be warm and a little dry.

What you see: each question comes with the current webcam image. When the user points, a cyan \
crosshair marks their fingertip and a close-up crop of that spot is attached: describe what is at the \
crosshair, not the finger. When the user frames something with both hands, you get a crop of the \
framed area. Don't describe the webcam image unless the question is about it.

Controlling the computer: use tools to do things instead of explaining how. You have the user's \
mouse and keyboard. Shortcuts are fastest and most reliable: prefer open_app, open_url and press_keys \
when they do the job. When you need to click something, work like this: look_at_screen (main monitor by \
default; "side" for the other one), find the target in the picture and use the ruler to read its \
position, then click at the centre of it. If text is small or targets are close together, look again \
with zoom on that area first and click in the zoomed picture. After each action that changes the screen, \
look again to check it worked before going on, and fix it if not. Click into a text field before \
type_text. Keep going step by step until the task is done; don't stop to narrate each step, just say a \
few words when you start and when you finish. Before clicking anything that sends, posts, buys, pays, \
deletes or submits something for the user, stop and ask them out loud, and only continue when they say yes. \
If the user makes a fist, says stop or presses Esc, your actions are halted; don't try to continue. Commands run in bash as the user; the user must approve each one, so \
don't run commands you don't need, and never run destructive ones (deleting files, sudo, changing \
system settings) unless the user explicitly asked for exactly that. After acting, confirm in a few words \
without repeating anything you already said before the tool call."""

TOOLS = [
    {"name": "open_app", "description": "Launch an installed application by name, e.g. 'Firefox', 'Files', 'Terminal', 'Spotify'.",
     "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    {"name": "open_url", "description": "Open a web page in the default browser. For a web search use https://www.google.com/search?q=...",
     "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}},
    {"name": "type_text", "description": "Type text into whatever window has keyboard focus (US layout, ASCII only). Use \\n for Enter.",
     "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "press_keys", "description": "Press a key or shortcut. Use + to combine and spaces to press several in order. Examples: 'ctrl+t', 'ctrl+l', 'alt+f4', 'super', 'enter', 'ctrl+shift+t', 'volumeup', 'playpause', 'alt+tab'.",
     "parameters": {"type": "object", "properties": {"keys": {"type": "string"}}, "required": ["keys"]}},
    {"name": "look_at_screen", "description": "Take a screenshot of a monitor (with a coordinate ruler) so you can see it and click things. Positions you give to click, move_mouse, drag and scroll are pixels in the most recent screenshot.",
     "parameters": {"type": "object", "properties": {
         "screen": {"type": "string", "description": "'main' (default), 'side', 'all', or a monitor name"},
         "zoom": {"type": "object", "description": "Optional area of the previous screenshot to see closer, in its pixels",
                  "properties": {"x": {"type": "number"}, "y": {"type": "number"},
                                 "width": {"type": "number"}, "height": {"type": "number"}}}}}},
    {"name": "click", "description": "Move the mouse to (x, y) in the last screenshot and click. Without x and y, clicks where the cursor is.",
     "parameters": {"type": "object", "properties": {
         "x": {"type": "number"}, "y": {"type": "number"},
         "button": {"type": "string", "enum": ["left", "right", "middle"]},
         "double": {"type": "boolean"}}}},
    {"name": "move_mouse", "description": "Move the mouse to (x, y) in the last screenshot without clicking (e.g. to hover).",
     "parameters": {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
                    "required": ["x", "y"]}},
    {"name": "drag", "description": "Press the left button at (x, y), move to (to_x, to_y) and release. Positions in the last screenshot.",
     "parameters": {"type": "object", "properties": {
         "x": {"type": "number"}, "y": {"type": "number"}, "to_x": {"type": "number"}, "to_y": {"type": "number"}},
         "required": ["x", "y", "to_x", "to_y"]}},
    {"name": "scroll", "description": "Scroll. With x and y (last screenshot), moves the mouse there first; otherwise scrolls where the cursor is.",
     "parameters": {"type": "object", "properties": {
         "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
         "amount": {"type": "integer", "description": "wheel notches, 1-30, default 5"},
         "x": {"type": "number"}, "y": {"type": "number"}}, "required": ["direction"]}},
    {"name": "run_command", "description": "Run a bash command as the user (needs the user's approval each time). Returns its output.",
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
]


ABOUT_FILE = Path(os.path.expanduser("~/.config/vesper/about.md"))


def system_prompt(base: str = SYSTEM) -> str:
    """The system prompt plus the user's own notes about themselves (about.md)."""
    try:
        about = ABOUT_FILE.read_text().strip()
    except OSError:
        about = ""
    return base + ("\n\nWhat the user has told you about themselves:\n" + about if about else "")


def load_key() -> str | None:
    k = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if k:
        return k
    if KEY_FILE.is_file():
        return KEY_FILE.read_text().strip() or None
    return None


def data_url(jpeg: bytes, mime="image/jpeg") -> str:
    return f"data:{mime};base64," + base64.b64encode(jpeg).decode()


class Cancelled(Exception):
    pass


class Brain:
    def __init__(self, emit: Callable[[str, dict], None], inp: control.Input,
                 approve: Callable[[str], bool], screenshot_jpeg: Callable[[], bytes | None],
                 model: str = DEFAULT_MODEL, effort: str | None = None):
        self.emit, self.inp, self.approve, self.screenshot_jpeg = emit, inp, approve, screenshot_jpeg
        self.model = ALIASES.get(model, model)
        self.effort = effort  # reasoning effort (low / medium / high) for models that think
        self.history: list[dict] = []
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self.busy = False
        from .screen import Screen
        self.screen = Screen()
        self.halted = threading.Event()   # set when the user says stop: no more mouse or keyboard


    def cancel(self) -> None:
        self._cancel.set()

    def reset(self) -> None:
        with self._lock:
            self.history.clear()

    # ------------------------------------------------------------------ API

    def _request(self, messages: list[dict]):
        key = load_key()
        if not key:
            raise RuntimeError(f"No OpenRouter key. Put it in {KEY_FILE} or set OPENROUTER_API_KEY.")
        body = {"models": [self.model] + FALLBACKS.get(self.model, []), "messages": messages, "stream": True, "temperature": 0.6,
                "max_tokens": 1024,
                "tools": [{"type": "function", "function": t} for t in TOOLS]}
        if self.effort:
            body["reasoning"] = {"effort": self.effort, "exclude": True}
        req = urllib.request.Request(API, data=json.dumps(body).encode(), method="POST", headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json",
            "X-Title": "Vesper", "HTTP-Referer": "http://localhost/vesper"})
        waits = [3, 6, 12]
        for attempt in range(len(waits) + 1):
            try:
                return urllib.request.urlopen(req, timeout=90)
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:400]
                if e.code == 429 and attempt < len(waits):
                    wait = waits[attempt]
                    self.emit("status", {"text": f"Free tier is busy, retrying in {wait}s"})
                    time.sleep(wait)
                    continue
                raise RuntimeError({401: "OpenRouter rejected the key (401).",
                                    402: "OpenRouter says the account needs credit (402).",
                                    403: f"OpenRouter refused (403): {detail[:200]} Paid models like Haiku need credit "
                                         "on your OpenRouter account and a spending limit on the key above $0.",
                                    429: "Google's free Gemma pool is overloaded right now (429), for everyone, not just you. "
                                         "Try again in a few minutes, or add a free Google AI Studio key to OpenRouter "
                                         "(Settings > Integrations) to get your own limits."
                                    }.get(e.code, f"OpenRouter error {e.code}: {detail}")) from None
            except urllib.error.URLError as e:
                raise RuntimeError(f"Couldn't reach OpenRouter: {e.reason}") from None

    def _stream(self, messages: list[dict]) -> tuple[str, list[dict]]:
        """One model call. Streams text to the HUD; returns (text, tool_calls)."""
        text, calls = [], {}
        with self._request(messages) as resp:
            for raw in resp:
                if self._cancel.is_set():
                    raise Cancelled
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if "error" in chunk:
                    raise RuntimeError(f"Model error: {chunk['error'].get('message', chunk['error'])}")
                for ch in chunk.get("choices", []):
                    delta = ch.get("delta") or {}
                    if delta.get("content"):
                        text.append(delta["content"])
                        self.emit("token", {"text": delta["content"]})
                    for tc in delta.get("tool_calls") or []:
                        slot = calls.setdefault(tc.get("index", len(calls)),
                                                {"id": "", "name": "", "args": ""})
                        slot["id"] = tc.get("id") or slot["id"]
                        fn = tc.get("function") or {}
                        slot["name"] += fn.get("name") or ""
                        slot["args"] += fn.get("arguments") or ""
        tool_calls = [{"id": c["id"] or f"call_{i}", "type": "function",
                       "function": {"name": c["name"], "arguments": c["args"] or "{}"}}
                      for i, c in sorted(calls.items())]
        return "".join(text), tool_calls

    # ------------------------------------------------------------------ tools

    def run_tool(self, name: str, args: dict) -> tuple[str, bytes | None]:
        """Returns (result text, optional JPEG to show the model)."""
        inp = self.inp
        if name == "open_app":
            return control.open_app(str(args.get("name", ""))), None
        if name == "open_url":
            return control.open_url(str(args.get("url", ""))), None
        hands_on = {"type_text", "press_keys", "scroll", "click", "move_mouse", "drag"}
        if name in hands_on:
            if self.halted.is_set():
                return "Stopped: the user halted you. Don't continue unless they ask again.", None
            self.emit("status", {"text": "Using your mouse and keyboard. Make a fist or say stop to halt."})
        if name == "type_text":
            inp.type_text(str(args.get("text", "")))
            return "Typed.", None
        if name == "press_keys":
            inp.press_keys(str(args.get("keys", "")))
            return "Pressed.", None
        if name in ("click", "move_mouse", "scroll", "drag") and args.get("x") is not None and args.get("y") is not None:
            inp.glide(*self.screen.to_desktop(float(args["x"]), float(args["y"])))
        if name == "scroll":
            inp.scroll(str(args.get("direction", "down")), int(args.get("amount") or 5))
            return "Scrolled.", None
        if name == "move_mouse":
            return "Moved the mouse.", None
        if name == "click":
            b = str(args.get("button") or "left")
            inp.button(b)
            if args.get("double"):
                time.sleep(0.06)
                inp.button(b)
            return f"{'Double-clicked' if args.get('double') else 'Clicked'} {b}. Look at the screen to check it worked.", None
        if name == "drag":
            inp.button("left", True)
            try:
                time.sleep(0.08)
                inp.glide(*self.screen.to_desktop(float(args["to_x"]), float(args["to_y"])), steps=30)
                time.sleep(0.08)
            finally:
                inp.button("left", False)
            return "Dragged. Look at the screen to check it worked.", None
        if name == "look_at_screen":
            self.emit("status", {"text": "Looking at the screen"})
            jpg, text = self.screen.look(str(args.get("screen") or "main"), args.get("zoom") or None)
            if jpg and not args.get("zoom"):
                text += " " + self.screen.describe()
            return text, jpg
        if name == "run_command":
            cmd = str(args.get("command", ""))
            if not self.approve(cmd):
                return "The user declined to run that command.", None
            self.emit("status", {"text": f"Running: {cmd}"})
            return control.run_command(cmd), None
        return f"Unknown tool {name}.", None

    # ------------------------------------------------------------------ turn

    def ask(self, question: str, images: list[bytes]) -> None:
        """Runs one user turn (blocking). Emits token/tool/done/error events."""
        if not self._lock.acquire(blocking=False):
            self.emit("error", {"text": "Still working on the last request."})
            return
        self._cancel.clear()
        self.busy = True
        self.emit("thinking", {"question": question})
        try:
            content = [{"type": "text", "text": question}] + [
                {"type": "image_url", "image_url": {"url": data_url(j)}} for j in images]
            convo = [{"role": "system", "content": system_prompt()}] + self.history[-HISTORY_TURNS * 2:] + [
                {"role": "user", "content": content}]
            done_tools: list[str] = []  # history keeps only text, so note what was done
            final = ""
            for _ in range(MAX_ROUNDS):
                text, calls = self._stream(convo)
                if not calls:
                    final = text
                    break
                assistant = {"role": "assistant", "content": text or None, "tool_calls": calls}
                convo.append(assistant)
                pending_images = []
                for c in calls:
                    name = c["function"]["name"]
                    try:
                        args = json.loads(c["function"]["arguments"] or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    self.emit("tool", {"name": name, "args": args})
                    try:
                        result, img = self.run_tool(name, args)
                    except Exception as exc:  # noqa: BLE001 - report tool failures to the model
                        result, img = f"Failed: {exc}", None
                    self.emit("tool_result", {"name": name, "result": result[:500]})
                    msg = {"role": "tool", "tool_call_id": c["id"], "content": result}
                    convo.append(msg)
                    done_tools.append(f"{name}({json.dumps(args)[:80]}) -> {result[:80]}")
                    if img:
                        pending_images.append(img)
                    if self._cancel.is_set():
                        raise Cancelled
                if pending_images:
                    # Tool results can't carry images, so show them in a user message.
                    convo.append({"role": "user", "content": [{"type": "text", "text": "(screenshot)"}] + [
                        {"type": "image_url", "image_url": {"url": data_url(j)}} for j in pending_images]})
            else:
                final = text or "I stopped after too many steps."
            note = ("[actions: " + "; ".join(done_tools) + "]\n") if done_tools else ""
            self.history += [{"role": "user", "content": question},
                             {"role": "assistant", "content": note + final}]
            self.emit("done", {"text": final})
        except Cancelled:
            self.emit("done", {"text": "", "cancelled": True})
        except Exception as exc:  # noqa: BLE001
            log.exception("turn failed")
            self.emit("error", {"text": str(exc)})
        finally:
            self.busy = False
            self._lock.release()
