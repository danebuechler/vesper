#!/usr/bin/env bash
# What the Vesper app icon runs: start Vesper in the background (log in ~/.cache/vesper/vesper.log)
# and stop it when its window is closed.
mkdir -p "$HOME/.cache/vesper"
exec "$(dirname "$(readlink -f "$0")")/vesper.sh" --quit-with-window "$@" >>"$HOME/.cache/vesper/vesper.log" 2>&1
