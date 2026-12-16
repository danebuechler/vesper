"""Grab one frame of each monitor through the ScreenCast portal (PipeWire) and exit.

Unlike the Screenshot portal, this doesn't flash the screen or play the shutter sound.
The first time, GNOME asks which screens to share (pick all of them); the choice is
remembered with a restore token in ~/.config/vesper/screencast_token, so later grabs
ask nothing.

Run with the system Python (needs PyGObject and GStreamer's pipewiresrc):
    /usr/bin/python3 screencast_helper.py OUT_DIR [TIMEOUT_S]
Prints one JSON line: {"frames": [{"file", "width", "height", "x", "y", "w", "h"}...]}, where file
holds raw BGR pixels, width x height is the frame size and x, y, w, h is where that monitor sits
on the desktop (logical pixels). Exits 1 with a reason on stderr if it can't.
"""
import json
import os
import sys
from pathlib import Path

import gi

gi.require_version("Gio", "2.0")
gi.require_version("Gst", "1.0")
from gi.repository import Gio, GLib, Gst  # noqa: E402

TOKEN_FILE = Path.home() / ".config/vesper/screencast_token"
out_dir = Path(sys.argv[1])
timeout = int(sys.argv[2]) if len(sys.argv) > 2 else 60

Gst.init(None)
bus = Gio.bus_get_sync(Gio.BusType.SESSION)
sender = bus.get_unique_name()[1:].replace(".", "_")
PORTAL, PATH, IFACE = "org.freedesktop.portal.Desktop", "/org/freedesktop/portal/desktop", "org.freedesktop.portal.ScreenCast"
_n = [0]


def fail(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)


def request(method, args_fmt, args, wait=timeout):
    """Call a portal method that answers through a Request object; return its results."""
    _n[0] += 1
    token = f"vesper{os.getpid()}_{_n[0]}"
    handle = f"/org/freedesktop/portal/desktop/request/{sender}/{token}"
    loop, res = GLib.MainLoop(), {}

    def on_response(_c, _s, _p, _i, _sig, params):
        res["code"], res["results"] = params.unpack()
        loop.quit()

    sub = bus.signal_subscribe(PORTAL, "org.freedesktop.portal.Request", "Response", handle, None,
                               Gio.DBusSignalFlags.NO_MATCH_RULE, on_response)
    args[-1]["handle_token"] = GLib.Variant("s", token)
    bus.call_sync(PORTAL, PATH, IFACE, method, GLib.Variant(args_fmt, tuple(args)), None,
                  Gio.DBusCallFlags.NONE, 10000, None)
    GLib.timeout_add_seconds(wait, loop.quit)
    loop.run()
    bus.signal_unsubscribe(sub)
    if res.get("code") != 0:
        fail(f"{method}: {'cancelled' if res.get('code') == 1 else 'refused' if 'code' in res else 'no answer'}")
    return res["results"]


session = request("CreateSession", "(a{sv})", [{"session_handle_token": GLib.Variant("s", f"vs{os.getpid()}")}])["session_handle"]
try:
    opts = {"types": GLib.Variant("u", 1), "multiple": GLib.Variant("b", True),
            "cursor_mode": GLib.Variant("u", 2), "persist_mode": GLib.Variant("u", 2)}
    if TOKEN_FILE.is_file():
        opts["restore_token"] = GLib.Variant("s", TOKEN_FILE.read_text().strip())
    request("SelectSources", "(oa{sv})", [session, opts])
    started = request("Start", "(osa{sv})", [session, "", {}])
    if started.get("restore_token"):
        TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
        TOKEN_FILE.write_text(started["restore_token"])
        TOKEN_FILE.chmod(0o600)
    streams = started.get("streams") or []
    if not streams:
        fail("no screens shared")

    ret, fds = bus.call_with_unix_fd_list_sync(PORTAL, PATH, IFACE, "OpenPipeWireRemote",
                                               GLib.Variant("(oa{sv})", (session, {})), GLib.VariantType("(h)"),
                                               Gio.DBusCallFlags.NONE, 10000, None, None)
    fd = fds.get(ret.unpack()[0])

    frames = []
    for i, (node, props) in enumerate(streams):
        pipe = Gst.parse_launch(
            f"pipewiresrc fd={os.dup(fd)} path={node} always-copy=true ! videoconvert ! "
            f"video/x-raw,format=BGR ! appsink name=sink max-buffers=1 drop=true sync=false")
        pipe.set_state(Gst.State.PLAYING)
        sample = pipe.get_by_name("sink").emit("try-pull-sample", 5 * Gst.SECOND)
        if sample is None:
            pipe.set_state(Gst.State.NULL)
            continue
        s = sample.get_caps().get_structure(0)
        w, h = s.get_value("width"), s.get_value("height")
        buf = sample.get_buffer()
        ok, info = buf.map(Gst.MapFlags.READ)
        stride = len(info.data) // h
        path = out_dir / f"vesper-cast-{os.getpid()}-{i}.bgr"
        with open(path, "wb") as f:
            os.chmod(path, 0o600)
            for row in range(h):  # drop row padding
                f.write(info.data[row * stride: row * stride + w * 3])
        buf.unmap(info)
        pipe.set_state(Gst.State.NULL)
        px, py = props.get("position", (0, 0))
        lw, lh = props.get("size", (w, h))
        frames.append({"file": str(path), "width": w, "height": h, "x": px, "y": py, "w": lw, "h": lh})
    os.close(fd)
    if not frames:
        fail("no frames arrived")
    print(json.dumps({"frames": frames}))
finally:
    try:
        bus.call_sync(PORTAL, session, "org.freedesktop.portal.Session", "Close", None, None,
                      Gio.DBusCallFlags.NONE, 3000, None)
    except GLib.Error:
        pass
