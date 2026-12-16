#!/usr/bin/env bash
# Start Vesper. Extra arguments go to python -m vesper (try --help).
# Starting it again replaces a copy that's already running (e.g. to pick up changes).
cd "$(dirname "$(readlink -f "$0")")" || exit 1
if pkill -f "[p]ython -m vesper( |$)" 2>/dev/null; then
  echo "Stopping the Vesper that was already running…"
  # Give it up to 10 s to let go of the camera and port, then force it.
  for _ in $(seq 1 40); do pgrep -f "[p]ython -m vesper( |$)" >/dev/null || break; sleep 0.25; done
  pkill -9 -f "[p]ython -m vesper( |$)" 2>/dev/null && sleep 0.5
fi
exec .venv/bin/python -m vesper "$@"
