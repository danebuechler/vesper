import argparse
import logging

from .server import serve


def main() -> None:
    ap = argparse.ArgumentParser(prog="vesper", description=__doc__)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--camera", default="/dev/video0")
    ap.add_argument("--backend", choices=["claude", "openrouter"], default="claude",
                    help="claude: your Claude subscription through Claude Code (default); "
                         "openrouter: an OpenRouter key")
    ap.add_argument("--model", help="claude: haiku (default), sonnet, opus. "
                                    "openrouter: a model id or gemma, gemma-26b, haiku (default gemma)")
    ap.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"],
                    help="reasoning effort (default: low with the claude backend)")
    ap.add_argument("--voice", help="Kokoro voice, e.g. bf_emma (default), bf_isabella, bm_george, "
                                    "bm_lewis, af_heart, am_michael")
    ap.add_argument("--screen", default="auto",
                    help="where to open the window: auto (a portrait monitor if there is one), main, "
                         "or a monitor name such as HDMI-1")
    ap.add_argument("--quit-with-window", action="store_true",
                    help="stop Vesper when its window is closed (used by the app launcher)")
    ap.add_argument("--no-browser", action="store_true", help="don't open the HUD automatically")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if a.backend == "claude":
        model, effort = a.model or "haiku", a.effort or "low"
    else:
        from .brain import DEFAULT_MODEL
        model, effort = a.model or DEFAULT_MODEL, a.effort
    serve(a.port, a.camera, model, not a.no_browser, effort, a.backend, a.voice, a.screen, a.quit_with_window)


main()
