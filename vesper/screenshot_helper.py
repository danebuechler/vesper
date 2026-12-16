"""Take a screenshot through the XDG desktop portal and print the file path.

Run with the system Python (it needs PyGObject): /usr/bin/python3 screenshot_helper.py
GNOME refuses its private screenshot D-Bus API to ordinary apps, so this asks the
portal. The first time, GNOME may ask you to allow it.
"""
import sys
from urllib.parse import unquote, urlparse

import gi

gi.require_version("Gio", "2.0")
from gi.repository import Gio, GLib  # noqa: E402

bus = Gio.bus_get_sync(Gio.BusType.SESSION)
loop = GLib.MainLoop()
result = {}
token = "vesper%d" % GLib.random_int_range(0, 1 << 30)
sender = bus.get_unique_name()[1:].replace(".", "_")
handle = f"/org/freedesktop/portal/desktop/request/{sender}/{token}"


def on_response(_c, _s, _p, _i, _sig, params):
    code, res = params.unpack()
    result["code"], result["uri"] = code, res.get("uri")
    loop.quit()


bus.signal_subscribe("org.freedesktop.portal.Desktop", "org.freedesktop.portal.Request", "Response",
                     handle, None, Gio.DBusSignalFlags.NO_MATCH_RULE, on_response)
opts = {"handle_token": GLib.Variant("s", token), "interactive": GLib.Variant("b", False)}
bus.call_sync("org.freedesktop.portal.Desktop", "/org/freedesktop/portal/desktop",
              "org.freedesktop.portal.Screenshot", "Screenshot",
              GLib.Variant("(sa{sv})", ("", opts)), None, Gio.DBusCallFlags.NONE, 5000, None)
GLib.timeout_add_seconds(int(sys.argv[1]) if len(sys.argv) > 1 else 30, loop.quit)
loop.run()
if result.get("code") != 0 or not result.get("uri"):
    print("denied" if "code" in result else "timeout", file=sys.stderr)
    sys.exit(1)
print(unquote(urlparse(result["uri"]).path))
