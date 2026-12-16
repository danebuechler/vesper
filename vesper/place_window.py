"""Move Vesper's Chrome window onto a given monitor and make it fill it.

GNOME (mutter) ignores the position a newly opened window asks for, but it does follow
the standard EWMH requests that window managers take from pagers and tools. Chrome is
started as an X11 window (XWayland) for this, and this module sends those requests
through libX11 with ctypes, so nothing extra needs installing.

    python -m vesper.place_window X Y W H [--title Vesper] [--fullscreen]
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import time

Window = Atom = ctypes.c_ulong


class XClientMessageEvent(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("serial", ctypes.c_ulong), ("send_event", ctypes.c_int),
                ("display", ctypes.c_void_p), ("window", Window), ("message_type", Atom),
                ("format", ctypes.c_int), ("data", ctypes.c_long * 5)]


class XEvent(ctypes.Union):
    _fields_ = [("xclient", XClientMessageEvent), ("pad", ctypes.c_long * 24)]


class XClassHint(ctypes.Structure):
    _fields_ = [("res_name", ctypes.c_char_p), ("res_class", ctypes.c_char_p)]


ClientMessage = 33
SubstructureRedirectMask = 1 << 20
SubstructureNotifyMask = 1 << 19


def _lib():
    x = ctypes.CDLL(ctypes.util.find_library("X11") or "libX11.so.6")
    x.XOpenDisplay.restype = ctypes.c_void_p
    x.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x.XDefaultRootWindow.restype = Window
    x.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
    x.XInternAtom.restype = Atom
    x.XInternAtom.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    x.XQueryTree.argtypes = [ctypes.c_void_p, Window, ctypes.POINTER(Window), ctypes.POINTER(Window),
                             ctypes.POINTER(ctypes.POINTER(Window)), ctypes.POINTER(ctypes.c_uint)]
    x.XFetchName.argtypes = [ctypes.c_void_p, Window, ctypes.POINTER(ctypes.c_char_p)]
    x.XGetClassHint.argtypes = [ctypes.c_void_p, Window, ctypes.POINTER(XClassHint)]
    x.XSendEvent.argtypes = [ctypes.c_void_p, Window, ctypes.c_int, ctypes.c_long, ctypes.POINTER(XEvent)]
    x.XFlush.argtypes = [ctypes.c_void_p]
    x.XCloseDisplay.argtypes = [ctypes.c_void_p]
    x.XFree.argtypes = [ctypes.c_void_p]
    x.XGetWindowProperty.argtypes = [ctypes.c_void_p, Window, Atom, ctypes.c_long, ctypes.c_long, ctypes.c_int,
                                     Atom, ctypes.POINTER(Atom), ctypes.POINTER(ctypes.c_int),
                                     ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_ulong),
                                     ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte))]
    return x


def _title(x, d, w) -> str:
    """_NET_WM_NAME (UTF-8, what Chrome sets), else WM_NAME."""
    t, f, n, after = Atom(), ctypes.c_int(), ctypes.c_ulong(), ctypes.c_ulong()
    data = ctypes.POINTER(ctypes.c_ubyte)()
    if x.XGetWindowProperty(d, w, x.XInternAtom(d, b"_NET_WM_NAME", 0), 0, 256, 0,
                            x.XInternAtom(d, b"UTF8_STRING", 0), ctypes.byref(t), ctypes.byref(f),
                            ctypes.byref(n), ctypes.byref(after), ctypes.byref(data)) == 0 and data:
        text = bytes(data[:n.value]).decode(errors="replace")
        x.XFree(data)
        if text:
            return text
    name = ctypes.c_char_p()
    if x.XFetchName(d, w, ctypes.byref(name)) and name.value:
        return name.value.decode(errors="replace")
    return ""


def _find(x, d, root, title: str) -> int | None:
    stack = [root]
    while stack:
        w = stack.pop()
        hint = XClassHint()
        if x.XGetClassHint(d, w, ctypes.byref(hint)) and (hint.res_class or b"").lower() in (b"vesper", b"google-chrome") \
                and _title(x, d, w) == title:
            return w
        r, p, kids, n = Window(), Window(), ctypes.POINTER(Window)(), ctypes.c_uint()
        if x.XQueryTree(d, w, ctypes.byref(r), ctypes.byref(p), ctypes.byref(kids), ctypes.byref(n)):
            stack.extend(kids[i] for i in range(n.value))
            if kids:
                x.XFree(kids)
    return None


def _send(x, d, root, win, msg: str, *data: int) -> None:
    ev = XEvent()
    ev.xclient.type = ClientMessage
    ev.xclient.send_event = 1
    ev.xclient.window = win
    ev.xclient.message_type = x.XInternAtom(d, msg.encode(), 0)
    ev.xclient.format = 32
    for i, v in enumerate(data):
        ev.xclient.data[i] = v
    x.XSendEvent(d, root, 0, SubstructureRedirectMask | SubstructureNotifyMask, ctypes.byref(ev))
    x.XFlush(d)


def place(x0: int, y0: int, w: int, h: int, title: str = "Vesper", fullscreen: bool = True,
          wait: float = 15.0) -> bool:
    x = _lib()
    d = x.XOpenDisplay(None)
    if not d:
        return False
    try:
        root = x.XDefaultRootWindow(d)
        deadline, win = time.time() + wait, None
        while win is None and time.time() < deadline:
            win = _find(x, d, root, title)
            if win is None:
                time.sleep(0.3)
        if win is None:
            return False
        atom = lambda s: x.XInternAtom(d, s.encode(), 0)  # noqa: E731
        # Un-maximize, move and size (gravity static, all four values given, source = pager).
        _send(x, d, root, win, "_NET_WM_STATE", 0, atom("_NET_WM_STATE_MAXIMIZED_VERT"),
              atom("_NET_WM_STATE_MAXIMIZED_HORZ"), 2)
        _send(x, d, root, win, "_NET_MOVERESIZE_WINDOW", 10 | (0xF << 8) | (2 << 12), x0, y0, w, h)
        if fullscreen:
            time.sleep(0.4)  # let it land on the new monitor first
            _send(x, d, root, win, "_NET_WM_STATE", 1, atom("_NET_WM_STATE_FULLSCREEN"), 0, 2)
        return True
    finally:
        x.XCloseDisplay(d)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("geometry", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    ap.add_argument("--title", default="Vesper")
    ap.add_argument("--no-fullscreen", action="store_true")
    a = ap.parse_args()
    ok = place(*a.geometry, title=a.title, fullscreen=not a.no_fullscreen)
    print("placed" if ok else "window not found")


if __name__ == "__main__":
    main()
