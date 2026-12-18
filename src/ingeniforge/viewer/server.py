"""Small local web server that shows the models it was given, one per conversation.

Run:  uv run python -m ingeniforge.viewer.server [--port 8765] [--open]

The MCP server posts the model after each change (see client.py); the page asks for the
version several times a second and reloads the model when it changes. Standard library only,
bound to 127.0.0.1. It is a separate process, so that the page keeps the same address when
Claude restarts the MCP server. Each MCP server is a session: the page shows one of them and lists
the others. It stops by itself after IDLE_S without any request.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
IDLE_S = 4 * 3600
MAX_BODY = 200 * 1024 * 1024
APP = "ingeniforge-viewer"
OLD_APP = "cadagent-viewer"  # the name before 2026-12-17: such a viewer is replaced
PAGE = Path(__file__).with_name("page.html")
API = 16  # an older viewer is replaced by the client (see client.py)
POSTS = (
    "/model",
    "/move",
    "/set",
    "/config",
    "/tick",
    "/lists",
    "/check",
    "/take",
    "/checked",
    "/stop",
    "/bye",
)
MAX_SESSIONS = 20  # models kept; the oldest closed ones go first
CLOSED_S = 60  # an MCP server that said nothing for so long is closed (it speaks every 3 s)
MAX_MOVE = 10_000
EMPTY = json.dumps({"parts": []}).encode()


class Shown:
    """The model of one conversation, and what the page asked about it."""

    def __init__(self) -> None:
        self.version, self.model = 0, EMPTY
        self.project = self.label = ""
        self.asked: dict[str, Any] = {}  # by the page, taken by the MCP server
        self.lists: dict[str, Any] = {}  # boxes ticked: sent apart, they change often
        self.checked: dict[str, Any] = {}  # collisions of the last motion played
        self.changed = self.heard = time.time()
        self.bye = False
        self.pinned = ""  # name of a version kept to compare: it does not change

    @property
    def open(self) -> bool:
        return not self.bye and time.time() - self.heard < CLOSED_S


class ViewerServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int = DEFAULT_PORT):
        super().__init__((HOST, port), _Handler)
        self.lock = threading.Lock()
        self.sessions: dict[Any, Shown] = {}  # the last changed at the end
        self.started = self.last_used = time.time()

    def shown(self, session: str | None = None) -> Shown:
        """The model of this session, or the last changed; an empty one if there is none."""
        with self.lock:
            if session is None:
                live = (s for s in reversed(self.sessions.values()) if not s.pinned)
                return next(live, None) or Shown()
            return next((s for k, s in self.sessions.items() if str(k) == session), None) or Shown()

    @property
    def version(self) -> int:
        return self.shown().version

    @property
    def model(self) -> bytes:
        return self.shown().model

    def put(self, body: bytes) -> int:
        told = json.loads(body)
        session = told.get("session", 0)
        with self.lock:
            s = self.sessions.pop(session, None) or Shown()
            self.sessions[session] = s
            s.model, s.version = body, s.version + 1
            s.project = str(told.get("project") or "")
            names = [p["name"] for p in told.get("parts", []) if not p.get("of")]
            s.label = s.project or ", ".join(names[:2]) + ("…" if names[2:] else "") or "vide"
            s.changed = s.heard = time.time()
            s.pinned = str(told.get("pinned") or "")
            s.bye = bool(s.pinned)
            if s.pinned:
                s.label = str((told.get("about") or {}).get("title") or s.pinned)
            for k in [k for k, o in self.sessions.items() if not o.open and o is not s]:
                o = self.sessions[k]
                again = s.project and o.project == s.project and o.pinned == s.pinned  # taken up
                if again or len(self.sessions) > MAX_SESSIONS:
                    del self.sessions[k]
            return s.version

    def listed(self) -> list[dict[str, Any]]:
        with self.lock:
            return [
                {"id": str(k), "project": s.project, "label": s.label, "version": s.version,
                 "open": s.open, "pinned": s.pinned,
                 "time": time.strftime("%H:%M", time.localtime(s.changed))}
                for k, s in reversed(self.sessions.items())
            ]  # fmt: skip

    @property
    def url(self) -> str:
        return f"http://{HOST}:{self.server_address[1]}"


class _Handler(BaseHTTPRequestHandler):
    server: ViewerServer

    def _local(self) -> bool:
        """Refuse other host names: a web page could otherwise reach us through its own DNS."""
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"{HOST}:{port}", f"localhost:{port}")

    def _send(self, body: bytes, kind: str = "application/json", code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        s = self.server
        s.last_used = time.time()
        path, _, query = self.path.partition("?")
        asked = parse_qs(query).get("s", [None])[0]  # without it: the last changed
        if not self._local():
            self._send(b"{}", code=403)
        elif path == "/":
            self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif path == "/version":
            state = {"app": APP, "api": API, "version": s.shown(asked).version}
            state["lists"] = s.shown(asked).lists
            state |= {"started": s.started, "sessions": s.listed()}
            self._send(json.dumps(state).encode())
        elif path == "/model":
            self._send(s.shown(asked).model)
        elif path == "/checked":
            self._send(json.dumps(s.shown(asked).checked).encode())
        else:
            self._send(b"{}", code=404)

    def do_POST(self) -> None:
        s = self.server
        s.last_used = time.time()
        size = int(self.headers.get("Content-Length") or 0)
        # A web page cannot add this header without our agreement (CORS), which we never give.
        if not self._local() or self.headers.get("X-Ingeniforge") != "1" or self.path not in POSTS:
            self._send(b"{}", code=403)
            return
        if (
            not 0
            < size
            <= (MAX_BODY if self.path in ("/model", "/checked", "/lists") else MAX_MOVE)
        ):
            self._send(b"{}", code=413)
            return
        body = self.rfile.read(size)
        if self.path != "/model":
            self._small(body)
            return
        try:
            version = s.put(body)
        except (ValueError, KeyError, TypeError, AttributeError):
            self._send(b"{}", code=400)
            return
        self._send(json.dumps({"version": version}).encode())

    def _small(self, body: bytes) -> None:
        """What is asked or answered, but the model. /move: the page asks for a move, /set: for
        other values of parameters, /check: for the collisions of a motion, /config: to keep or
        forget a configuration, /tick: to tick boxes or change the columns of the lists. /take: the
        MCP server that owns the model shown takes them. /checked: its answer. /lists: the boxes
        ticked now. /bye: it closes; its model stays. /stop: a newer client replaces this viewer."""
        s = self.server
        try:
            asked = json.loads(body)
            session = asked["session"]
        except (ValueError, KeyError, TypeError):
            self._send(b"{}", code=400)
            return
        if self.path == "/stop":
            self._send(b"{}")
            threading.Thread(target=s.shutdown, daemon=True).start()
            return
        with s.lock:
            shown = s.sessions.get(session)
            answer: dict[str, Any] = {}
            if shown is None:
                pass  # nothing sent yet, or the viewer was restarted
            elif self.path == "/move":
                shown.asked["moves"] = {**shown.asked.get("moves", {}), **asked.get("moves", {})}
            elif self.path == "/set":
                shown.asked["set"] = {**shown.asked.get("set", {}), **asked.get("set", {})}
            elif self.path == "/check":
                shown.asked["check"] = asked.get("check")
            elif self.path == "/config":
                shown.asked["config"] = [*shown.asked.get("config", []), asked.get("config")]
            elif self.path == "/tick":
                shown.asked["lists"] = [*shown.asked.get("lists", []), *asked.get("lists", [])]
            else:  # from the MCP server itself
                shown.heard, shown.bye = time.time(), self.path == "/bye"
                if self.path == "/checked":
                    shown.checked = asked
                elif self.path == "/lists":
                    shown.lists = asked.get("lists") or {}
                elif self.path == "/take":
                    answer, shown.asked = shown.asked, {}
        self._send(json.dumps(answer).encode())

    def log_message(self, *args: object) -> None:
        pass


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--open", action="store_true", help="open the page in the web browser")
    args = ap.parse_args(argv)
    try:
        server = ViewerServer(args.port)
    except OSError as e:
        url = f"http://{HOST}:{args.port}"
        print(f"Port {args.port} unavailable ({e.strerror}): the viewer may already run at {url}")
        if args.open:
            webbrowser.open(url)
        return

    def stop_when_idle() -> None:
        while time.time() - server.last_used < IDLE_S:
            time.sleep(30)
        server.shutdown()

    threading.Thread(target=stop_when_idle, daemon=True).start()
    print(f"ingeniforge viewer: {server.url}  (Ctrl+C to stop)", flush=True)
    if args.open:
        webbrowser.open(server.url)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()


if __name__ == "__main__":
    main()
