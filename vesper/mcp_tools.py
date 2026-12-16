"""A tiny MCP server (stdio, JSON-RPC) that gives Claude Code Vesper's tools.

Claude Code starts this process; each tool call is forwarded to the running Vesper
server (POST /tool with the per-launch token), which executes it, shows it in the
screen, and asks you before running shell commands.

Env: VESPER_URL, VESPER_TOKEN.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request

from .brain import TOOLS

URL = os.environ.get("VESPER_URL", "http://127.0.0.1:8765")
TOKEN = os.environ.get("VESPER_TOKEN", "")


def send(msg: dict) -> None:
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def call_tool(name: str, args: dict) -> dict:
    req = urllib.request.Request(f"{URL}/tool", method="POST",
                                 data=json.dumps({"name": name, "args": args}).encode(),
                                 headers={"Content-Type": "application/json", "X-Vesper-Token": TOKEN})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            res = json.load(r)
    except Exception as exc:  # noqa: BLE001
        return {"content": [{"type": "text", "text": f"Vesper didn't respond: {exc}"}], "isError": True}
    content = [{"type": "text", "text": res.get("text", "")}]
    if res.get("image"):
        content.append({"type": "image", "data": res["image"], "mimeType": "image/jpeg"})
    return {"content": content, "isError": bool(res.get("error"))}


PERMISSION_TOOL = {
    "name": "permission_prompt",
    "description": "Internal: Claude Code asks this before using a tool that isn't pre-approved. Never call it yourself.",
    "inputSchema": {"type": "object", "properties": {
        "tool_name": {"type": "string"}, "input": {"type": "object"}, "tool_use_id": {"type": "string"}},
        "required": ["tool_name", "input"]},
}


def permission(args: dict) -> dict:
    """Asks Vesper (read-only connector tools pass; anything else shows an Allow/Deny card)."""
    tool, inp = str(args.get("tool_name", "")), args.get("input") or {}
    req = urllib.request.Request(f"{URL}/permission", method="POST",
                                 data=json.dumps({"tool": tool, "input": inp}).encode(),
                                 headers={"Content-Type": "application/json", "X-Vesper-Token": TOKEN})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            ok = bool(json.load(r).get("allow"))
    except Exception:  # noqa: BLE001
        ok = False
    decision = {"behavior": "allow", "updatedInput": inp} if ok else \
        {"behavior": "deny", "message": "The user declined this action."}
    return {"content": [{"type": "text", "text": json.dumps(decision)}]}


def main() -> None:
    tools = [{"name": t["name"], "description": t["description"], "inputSchema": t["parameters"]} for t in TOOLS]
    tools.append(PERMISSION_TOOL)
    for line in sys.stdin:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        mid, method = msg.get("id"), msg.get("method")
        if mid is None:
            continue  # notification
        if method == "initialize":
            ver = (msg.get("params") or {}).get("protocolVersion", "2025-06-18")
            result = {"protocolVersion": ver, "capabilities": {"tools": {}},
                      "serverInfo": {"name": "vesper", "version": "1.0"}}
        elif method == "tools/list":
            result = {"tools": tools}
        elif method == "tools/call":
            p = msg.get("params") or {}
            if p.get("name") == "permission_prompt":
                result = permission(p.get("arguments") or {})
            else:
                result = call_tool(p.get("name", ""), p.get("arguments") or {})
        elif method == "ping":
            result = {}
        else:
            send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown method {method}"}})
            continue
        send({"jsonrpc": "2.0", "id": mid, "result": result})


if __name__ == "__main__":
    main()
