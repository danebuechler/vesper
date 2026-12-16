# Vesper

A desktop AI assistant that sees you through the webcam, tracks your hands, and controls your computer.
Hand tracking runs locally with MediaPipe. The brain is Claude Haiku on your Claude subscription by default
(through Claude Code), or any OpenRouter model with an API key.

## Setup

1. **Claude subscription (default).** Sign the `claude` command in to your account once:

   ```bash
   claude auth login
   ```

   Vesper runs Claude Code headless (`claude -p`) with all of Claude Code's own tools turned off; its only tools are
   Vesper's, served by a small MCP server (`vesper/mcp_tools.py`). Usage counts against your plan's limits.

   **OpenRouter instead:** put a key in `~/.config/vesper/openrouter_key` (chmod 600) or `OPENROUTER_API_KEY`, then
   start with `--backend openrouter` (default model: free Gemma 4 31B, falling back to 26B when it's busy).

2. Start it from the **Vesper** app in your app grid (right-click its icon in the dock > Pin to Dash to keep it
   there), or from a terminal:

   ```bash
   ~/vesper/vesper.sh                       # Claude Haiku, low effort
   ~/vesper/vesper.sh --model sonnet        # smarter, slower, uses more of your plan
   ~/vesper/vesper.sh --backend openrouter  # free Gemma on OpenRouter
   ```

   This opens the screen in a Google Chrome app window at http://localhost:8765. Chrome is needed for voice input.
   If you have a portrait monitor (taller than wide), Vesper opens full screen on it: the layout is one tall
   column made for 9:16, with the camera on top, a purple orb in the middle and the conversation below.
   `--screen main` opens a normal window instead, `--screen HDMI-1` picks a monitor by name. F11 leaves full screen.
   That window uses its own Chrome profile (`~/.config/vesper/chrome`), so allow the microphone once there.
   The app icon runs `vesper-app.sh`: Vesper runs in the background, logs to `~/.cache/vesper/vesper.log`, and
   stops when you close its window. The app entry is `~/.local/share/applications/vesper.desktop`.
   Other options: `--effort`, `--camera /dev/video0`, `--port 8765`, `--no-browser`, `-v`.

The `.venv` folder started as a copy of handmouse's environment, plus `kokoro-onnx`. To rebuild it elsewhere:
`python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`, then download the model files into `tts/`
(Kokoro: `kokoro-v1.0.int8.onnx` and `voices-v1.0.bin` from github.com/thewh1teagle/kokoro-onnx releases; optional
Piper fallback: the `piper` binary folder as `tts/piper/` and `en_GB-alba-medium.onnx` from github.com/rhasspy/piper).
The hand model (`models/hand_landmarker.task`) downloads itself on first run. None of these are in the repository.

## What it can do with your accounts (Claude backend)

Vesper's Claude also gets your **claude.ai connectors**: Google Calendar, Gmail, Drive, Docs, Notion, Spotify
(whatever is connected at claude.ai, Settings > Connectors). Ask "when is my soccer practice tonight?",
"any email from coach?", "what's on my calendar tomorrow?". It also has **web search** for public info
("when do the Seahawks play next?").

Vesper knows who you are from `~/.config/vesper/about.md` (your name, your account, and that family calendars
hold other people's events too). Edit that file to tell it more; it's read each time Vesper starts.

Reading is automatic. Anything that changes something (sending email, creating or editing events,
saving to Spotify) and every shell command needs your OK: Vesper **asks out loud** (“Should I send that
email? Say yes or no.”) and listens for your answer. “Yes / yeah / go ahead / do it” allows it; “no / don't /
cancel / wait / not now” declines it (if you say both, it declines). The Allow / Deny card works too. Connectors connect a few seconds
after Vesper starts, so the very first question right after launch may not see them.

## Talking to it

- **Just talk:** “Always listening” is on by default. Say “Vesper, open Spotify”, or “Vesper”, pause, then ask.
  After it answers you have about 6 seconds to follow up without saying “Vesper” again.
- **Hold Space** (page focused) or click **MIC** to talk without the wake word, or type in the box.
- The green bar under the name shows your mic level. If it doesn't move, Chrome is using the wrong mic
  (click the mic icon in the address bar, or Settings > Sound > Input).
- It won't answer itself: for about a second after it stops talking it ignores the mic, and anything that is mostly
  words it just said is dropped. You can pause for about 2 seconds mid-sentence, and after a reply you have about
  9 seconds to start a follow-up.
- Replies are spoken by **Kokoro**, an offline neural voice (default `bf_emma`, British female; files in `tts/`).
  Pick another with `--voice`: `bf_isabella`, `bf_alice`, `bm_george`, `bm_lewis`, `af_heart`, `af_bella`, `am_michael`…
  Piper (`tts/piper`) is the fallback if Kokoro can't load. “Voice replies” turns speech off.
  Say “stop”, press **Esc**, or make a **fist** to cut it off.

Voice input uses Chrome's Web Speech API, which sends your audio to Google for transcription.
Typing never leaves your machine except to OpenRouter.

## Gestures

| Gesture | What happens |
|---|---|
| Point with your index finger and hold still (~1 s) | “What am I pointing at?” Vesper gets the camera image with a crosshair at your fingertip plus a close-up. Say your own question in the next few seconds to replace the default one. |
| Pinch thumb + index on **both** hands, then let go | Frames a box between your hands and asks about what's inside it |
| Open palm held | Start listening |
| Fist held | Stop talking / cancel what it's doing |

**Hand cursor** (toggle on the screen): your right hand's index finger moves the mouse,
thumb + index pinch holds the left button (tap = click, hold and move = drag), and a fist lets you reposition your hand
without moving the cursor. While it's on, pointing moves the mouse instead of asking.

## Controlling the computer

The model can call these tools:

| Tool | Notes |
|---|---|
| `open_app` | Launches any installed app by name (reads .desktop files, incl. Flatpak and Snap) |
| `open_url` | Opens http/https links, including web searches |
| `type_text`, `press_keys` | Virtual keyboard through `/dev/uinput` (works on Wayland). US layout, ASCII only |
| `look_at_screen` | Silent screen capture (no flash or sound; GNOME asks once which screens to share, remembered in `~/.config/vesper/screencast_token`) of the main monitor (or `side`, `all`, or a zoomed area) with a coordinate ruler, so the model can find things |
| `click`, `move_mouse`, `drag`, `scroll` | At positions in the last screenshot. The mouse glides there visibly so you can see where it's going |
| `run_command` | Runs bash as you. **Every command shows an Allow / Deny card** (and a notification) first |

Vesper works like this on its own: look at the screen, click or type, look again to check, repeat. It prefers
keyboard shortcuts when they do the job, and asks you out loud before clicking anything that sends, posts, buys,
deletes or submits. **Make a fist, say “stop” or press Esc** to halt it: it stops talking and can't touch the mouse or
keyboard again until your next question. Haiku is quick but sometimes misses small targets; for longer tasks try
`--model sonnet`. Vesper's own monitor (the portrait one) is never its “main” screen.

**Screenshots go to the model.** Whatever is on that monitor (open files, emails, passwords on screen) is sent to
Anthropic with the request. Close anything private before asking it to use the computer.

## Privacy and safety

- The server listens on 127.0.0.1 only. Requests need a per-launch token from the page, and the Host header
  must be localhost, so other websites in your browser can't drive it.
- Camera frames stay in memory. A frame is sent to the model (Anthropic or OpenRouter) only with a question (turn off “Send camera” to stop that,
  except for gesture questions, which always need the image). Screenshots are deleted right after they're sent.
- Conversation history keeps text only; images are never re-sent.

## Files

| File | What it does |
|---|---|
| `vesper/camera.py`, `vesper/tracker.py` | Webcam capture and MediaPipe hand landmarks (from handmouse) |
| `vesper/gestures.py` | Pose classification and the point / frame / palm / fist gestures |
| `vesper/control.py` | uinput keyboard and mouse, app launching, URLs, shell, screenshots |
| `vesper/brain.py` | System prompt, tool definitions and runner, OpenRouter client |
| `vesper/claude_brain.py` | Claude backend: a long-running `claude -p` process in stream-json |
| `vesper/mcp_tools.py` | MCP server that hands Vesper's tools to Claude Code |
| `vesper/server.py` | Vision loop, hand cursor, HTTP API, MJPEG stream, server-sent events |
| `vesper/web/index.html` | The screen: camera view with hand overlay, chat, voice in/out (portrait first; two columns when wide) |
| `vesper/web/static/orb.js` | The purple orb (Three.js shader, bundled in `static/`): its surface moves with your voice and Vesper's, and shifts with listening, thinking, speaking |
| `vesper/web/static/fonts/` | Geist and Geist Mono (SIL Open Font License, `OFL.txt`) |
| `vesper/place_window.py` | Moves the Chrome window onto the portrait monitor and makes it full screen |

## Known limits

- Only one app can use the webcam at once: stop handmouse (`handmouse-ctl stop`) before starting Vesper.
- OpenRouter's free models are often rate-limited upstream; Vesper retries, then tells you.
- Claude backend: "Forget chat" restarts the `claude` process; long chats keep earlier camera images in context.
- Multiple monitors: the hand cursor maps onto the whole desktop bounding box.
