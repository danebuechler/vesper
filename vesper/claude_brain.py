"""Vesper's brain on your Claude subscription: a long-running `claude -p` (Claude Code,
headless) process, talked to in stream-json.

Claude Code's built-in tools are all off (--tools ""); the only tools it has are
Vesper's, through the MCP server in mcp_tools.py. The conversation lives in the
process; "Forget chat" restarts it.
"""
from __future__ import annotations

import base64
import json
import re
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable

from .brain import SYSTEM, system_prompt

log = logging.getLogger("vesper.claude")

ROOT = Path(__file__).resolve().parent.parent
WORKDIR = Path(os.path.expanduser("~/.cache/vesper"))

SYSTEM_CLAUDE = SYSTEM + """

Your computer-control tools are named mcp__vesper__<tool>, for example mcp__vesper__open_app.

The user's own accounts: you have their claude.ai connectors, including Google Calendar, Gmail, \
Google Drive and Docs, Notion and Spotify (tools named mcp__claude_ai_<service>__<tool>). For anything about \
the user's own plans (practice, classes, meetings, "my schedule", "am I free", "what's next"), look in Google \
Calendar first: call list_calendars, then list_events for the right time range on every calendar the user \
has (team and shared calendars often hold practices), in the user's time zone, and answer with the time \
and place. For email questions, search Gmail. Reading is automatic; anything that changes \
something (sending email, creating or changing events, saving to a library) asks the user to approve it \
on screen first, so just call the tool when asked and say you need their OK.

Looking things up: you also have WebSearch and WebFetch. When the user asks for information you \
don't reliably know, such as a schedule (sports, school, transit, TV, events), opening hours, scores, \
weather, prices or news, find it yourself with WebSearch (and WebFetch on the best result if the search \
snippets aren't enough), then answer out loud with the specific facts: dates, times, opponents. Don't open \
a browser or tell the user to look it up; only open the page if they ask to see it. Keep it short: give \
the next few items unless they ask for all of them, and say where it came from in a few words. Today's \
date matters for schedules: work out which events are upcoming."""

# Claude Code's own tools that Vesper may use (everything else stays off).
BUILTIN_TOOLS = "WebSearch,WebFetch"


class ClaudeBrain:
    def __init__(self, emit: Callable[[str, dict], None], url: str, token: str,
                 model: str = "haiku", effort: str | None = "low"):
        self.emit, self.url, self.token = emit, url, token
        self.model, self.effort = model, effort
        self.busy = False
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()          # one turn at a time
        self._io = threading.Lock()            # stdin writes
        self._turn_done = threading.Event()
        self._turn_text: list[str] = []
        self._cancelled = False
        self._stderr: deque[str] = deque(maxlen=30)

    # ------------------------------------------------------------------ process

    def _cmd(self) -> list[str]:
        exe = shutil.which("claude") or os.path.expanduser("~/.local/bin/claude")
        mcp = {"mcpServers": {"vesper": {
            "type": "stdio", "command": sys.executable, "args": ["-m", "vesper.mcp_tools"],
            "env": {"VESPER_URL": self.url, "VESPER_TOKEN": self.token, "PYTHONPATH": str(ROOT)}}}}
        cmd = [exe, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
               "--include-partial-messages", "--model", self.model, "--tools", BUILTIN_TOOLS,
               "--system-prompt", system_prompt(SYSTEM_CLAUDE), "--mcp-config", json.dumps(mcp),
               # Vesper's own tools and web lookups run without asking; everything else (the
               # claude.ai connectors) goes through Vesper, which passes reads and asks on screen
               # before anything that changes something.
               "--allowedTools", "mcp__vesper," + BUILTIN_TOOLS,
               "--permission-prompt-tool", "mcp__vesper__permission_prompt",
               "--no-session-persistence", "--setting-sources", ""]
        if self.effort:
            cmd += ["--effort", self.effort]
        return cmd

    def _ensure(self) -> None:
        if self._proc and self._proc.poll() is None:
            return
        WORKDIR.mkdir(parents=True, exist_ok=True)
        # Use the subscription sign-in. Drop API keys and any Claude Code settings inherited from
        # a parent Claude session (e.g. CLAUDE_CODE_SIMPLE turns the account's connectors off).
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("ANTHROPIC_", "CLAUDE_CODE_", "CLAUDECODE"))}
        self._proc = subprocess.Popen(self._cmd(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, text=True, bufsize=1, cwd=WORKDIR, env=env)
        threading.Thread(target=self._read, args=(self._proc,), daemon=True).start()
        threading.Thread(target=self._read_err, args=(self._proc,), daemon=True).start()
        log.info("started claude (%s, effort %s)", self.model, self.effort)

    def warm(self) -> None:
        """Start the process ahead of the first question: claude.ai connectors connect in the
        background after start-up, so a cold first question wouldn't see the calendar."""
        def go():
            try:
                self._ensure()
            except OSError as exc:
                log.warning("couldn't start claude: %s", exc)
        threading.Thread(target=go, daemon=True).start()

    def _read_err(self, proc) -> None:
        for line in proc.stderr:
            self._stderr.append(line.rstrip())
            log.debug("claude stderr: %s", line.rstrip())

    def _read(self, proc) -> None:
        for line in proc.stdout:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = ev.get("type")
            if t == "stream_event":
                e = ev.get("event") or {}
                if e.get("type") == "content_block_delta" and (e.get("delta") or {}).get("type") == "text_delta":
                    txt = e["delta"].get("text", "")
                    self._turn_text.append(txt)
                    self.emit("token", {"text": txt})
            elif t == "assistant":
                for block in (ev.get("message") or {}).get("content") or []:
                    if block.get("type") == "tool_use" and not block.get("name", "").startswith("mcp__vesper__"):
                        inp = block.get("input") or {}
                        shown = {k: inp[k] for k in ("query", "q", "url", "calendarId", "timeMin", "timeMax")
                                 if k in inp}
                        name = re.sub(r"^mcp__claude_ai_", "", block["name"]).replace("__", ": ")
                        self.emit("tool", {"name": name, "args": shown})
            elif t == "result":
                if ev.get("is_error") and not self._cancelled:
                    self.emit("error", {"text": self._friendly(str(ev.get("result") or ev.get("subtype")))})
                    self.emit("done", {"text": "", "error": True})
                    # Start fresh next time (e.g. picks up a new sign-in).
                    threading.Thread(target=lambda: (self._kill(), time.sleep(1), self.warm()),
                                     daemon=True).start()
                else:
                    self.emit("done", {"text": "".join(self._turn_text), "cancelled": self._cancelled})
                self._turn_done.set()
        # process ended
        if not self._turn_done.is_set() and self.busy:
            err = " / ".join(list(self._stderr)[-3:]) or "it exited"
            self.emit("error", {"text": self._friendly(f"Claude Code stopped: {err}")})
            self._turn_done.set()

    @staticmethod
    def _friendly(msg: str) -> str:
        low = msg.lower()
        if "authenticate" in low or "oauth" in low or "log in" in low or "login" in low:
            return ("Claude Code isn't signed in to your subscription. In a terminal run: claude auth login "
                    "(or run claude and type /login), then ask again.")
        if "usage limit" in low or "rate limit" in low or "limit reached" in low:
            return "You've hit your Claude plan's usage limit for now. " + msg
        return msg

    def _write(self, obj: dict) -> None:
        with self._io:
            self._proc.stdin.write(json.dumps(obj) + "\n")
            self._proc.stdin.flush()

    # ------------------------------------------------------------------ Brain interface

    def ask(self, question: str, images: list[bytes]) -> None:
        if not self._lock.acquire(blocking=False):
            self.emit("error", {"text": "Still working on the last request."})
            return
        self.busy = True
        self._cancelled = False
        self._turn_text = []
        self._turn_done.clear()
        self.emit("thinking", {"question": question})
        try:
            self._ensure()
            content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": base64.b64encode(j).decode()}} for j in images]
            now = time.strftime("%A %B %-d %Y, %-I:%M %p %Z")
            content.append({"type": "text", "text": f"[{now}]\n{question}"})
            self._write({"type": "user", "message": {"role": "user", "content": content}})
            if not self._turn_done.wait(600):
                self.emit("error", {"text": "Claude took too long; restarting it."})
                self._kill()
        except (OSError, BrokenPipeError) as exc:
            self._kill()
            self.emit("error", {"text": f"Couldn't talk to Claude Code: {exc}"})
        finally:
            self.busy = False
            self._lock.release()

    def cancel(self) -> None:
        if not self.busy or not self._proc:
            return
        self._cancelled = True
        try:
            self._write({"type": "control_request", "request_id": "vesper-int",
                         "request": {"subtype": "interrupt"}})
        except OSError:
            pass
        # If the interrupt doesn't end the turn quickly, restart the process.
        threading.Timer(4.0, lambda: (not self._turn_done.is_set()) and self._kill_and_finish()).start()

    def _kill_and_finish(self) -> None:
        self._kill()
        self.emit("done", {"text": "", "cancelled": True})
        self._turn_done.set()

    def _kill(self) -> None:
        p, self._proc = self._proc, None
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(3)
            except subprocess.TimeoutExpired:
                p.kill()

    def reset(self) -> None:
        self._kill()  # a fresh process starts with an empty conversation
        self.warm()

    def close(self) -> None:
        self._kill()
