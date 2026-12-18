"""Sends the model of a toolbox to the viewer after each change.

A viewer problem must never disturb a tool: `update` catches everything and only writes to
stderr. Off unless the MCP server is started with --viewer or INGENIFORGE_VIEWER=1.
"""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import threading
import time
from contextlib import suppress
from typing import TYPE_CHECKING, Any

from ingeniforge.kernel.cached import edges_of, faces_of
from ingeniforge.mcp_server.assembly import UNITS
from ingeniforge.mcp_server.checklists import COLUMNS
from ingeniforge.viewer.mesh import part_mesh
from ingeniforge.viewer.server import API, APP, DEFAULT_PORT, HOST, OLD_APP

if TYPE_CHECKING:
    from ingeniforge.mcp_server.tools import CadToolbox

STEPS = 24  # positions checked when a motion is played
BEAT_S = 3  # how often an MCP server says that it is still there
TRUE = ("1", "true", "yes", "on")


def enabled_by_env() -> bool:
    return os.environ.get("INGENIFORGE_VIEWER", "").strip().lower() in TRUE


def port_from_env() -> int:
    try:
        return int(os.environ.get("INGENIFORGE_VIEWER_PORT", ""))
    except ValueError:
        return DEFAULT_PORT


class ViewerClient:
    def __init__(self, port: int | None = None, autostart: bool = True):
        self.port = port or port_from_env()
        self.autostart = autostart
        self.url = f"http://{HOST}:{self.port}"
        self.api = API
        self.by_hand: dict[str, dict[str, float]] = {}  # moves not told to the agent yet
        self._shown: dict[str, Any] | None = None  # shapes last sent
        self._bar = 0  # waiting steps last sent
        self._placed: list[dict[str, Any]] = []  # instances last sent
        self._nodes: list[dict[str, Any]] = []
        self._params: dict[str, dict[str, Any]] = {}  # parameters last sent
        self._project = ""  # name last sent
        self._words: tuple = ({}, {}, {}, None, None, [], {})  # as last sent
        self._last: dict[str, Any] = {}  # model last sent
        self._pins: dict[str, bytes] = {}  # versions kept to compare
        self._beat = 0.0
        self._listed = False  # is there a list to tick?
        self._told_lists: Any = None  # as last sent
        self._refused = ""  # why the last value set in the page was not taken
        self._meshes: dict[str, tuple[Any, dict]] = {}
        self._lock = threading.Lock()

    def start(self) -> None:
        """Start the viewer in the background if it is not running yet."""
        threading.Thread(target=self._safely, args=(self._ensure,), daemon=True).start()

    @property
    def link(self) -> str:
        """Opens the page on the model of this conversation."""
        return f"{self.url}/?s={os.getpid()}"

    def still_here(self, tb: CadToolbox) -> None:
        """Now and then, between two calls: this conversation is open. A viewer restarted by
        another one gets the model again; one that was stopped is left alone."""
        if self._shown is None or time.monotonic() - self._beat < BEAT_S:
            return
        self._beat = time.monotonic()
        with suppress(OSError, RuntimeError, ValueError):
            if self._version() == 0:
                self.update(tb)
                for body in self._pins.values():
                    self._request("POST", "/model", body)
            elif not self.follows:  # otherwise `asked` says it
                self._request("POST", "/take", self._me())

    def pin(self, tb: CadToolbox, name: str) -> bool:
        """Keep the present model in the list of the page, as `name`."""
        return bool(self.update(tb) and self._last and self._safely(self._pin, name))

    def _pin(self, name: str) -> bool:
        told = {**self._last, "session": f"{os.getpid()}:{name}", "pinned": name}
        self._pins[name] = json.dumps(told).encode()
        self._request("POST", "/model", self._pins[name])
        return True

    def close(self) -> None:
        with suppress(OSError, RuntimeError, ValueError):
            if self._shown is not None:
                self._request("POST", "/bye", self._me())

    @staticmethod
    def _me() -> bytes:
        return json.dumps({"session": os.getpid()}).encode()

    def update(self, tb: CadToolbox, tool: str = "", collisions: list | None = None) -> bool:
        """Send the model if it changed. True if the viewer has the current model."""
        return bool(self._safely(self._update, tb, tool, collisions))

    @property
    def follows(self) -> bool:
        """Is there something to move or to set in the page?"""
        return bool(self._placed or self._params or self._listed)

    def asked(self) -> dict[str, Any]:
        """What the user did in the page since the last call: {"moves": {"arm_1": {"angle":
        30}}, "check": {...}, "set": {"d_screw": 5}}."""
        if not self.follows:
            return {}
        with suppress(OSError, RuntimeError, ValueError):
            return self._request("POST", "/take", self._me())
        return {}

    def answer_check(self, tb: CadToolbox, check: dict[str, Any]) -> None:
        """Where a motion played in the page collides. The model does not change."""
        try:
            found = tb.t_check_motion(check["instance"], check["motion"], check["range"], STEPS)
            found = found["collisions"]
        except Exception as e:  # nothing to run into, or the model changed meanwhile
            print(f"ingeniforge viewer: motion not checked: {e}", file=sys.stderr, flush=True)
            found = None
        body = {"session": os.getpid(), "key": check["key"], "collisions": found}
        self._safely(self._request, "POST", "/checked", json.dumps(body).encode())

    def apply_moves(self, tb: CadToolbox, moves: dict[str, dict[str, float]]) -> bool:
        """Put the moves of the page in the model, and show the result."""
        try:
            hits, done = tb.move_instances(moves), True
        except Exception as e:  # the model changed meanwhile: the page goes back to it
            print(f"ingeniforge viewer: move refused: {e}", file=sys.stderr, flush=True)
            hits, done = None, False
        self._shown = None
        self.update(tb, "moved by hand", hits)
        return done

    def apply_values(self, tb: CadToolbox, values: dict[str, Any]) -> bool:
        """Parameters set in the page: the model is rebuilt, or the page told why not."""
        answer = tb.call("set_parameters", {"set": values})
        self._refused = "" if answer["ok"] else answer["error"]
        self._shown = None
        self.update(tb, "set by hand")
        self._refused = ""
        return answer["ok"]

    def apply_config(self, tb: CadToolbox, asked: dict[str, str]) -> bool:
        """The page keeps the present position under a name, or forgets one."""
        given = {asked["save"]: {"start_from": "now"}} if "save" in asked else {
            asked["remove"]: None}  # fmt: skip
        answer = tb.call("set_configurations", {"set": given})
        self._shown = None
        self.update(tb, "configuration")
        return answer["ok"]

    def apply_lists(self, tb: CadToolbox, asked: list[Any]) -> list[dict[str, Any]]:
        """Boxes ticked and columns changed in the page, one by one: what is no longer in the
        lists is left out. Returns what was done."""
        done = []
        for one in asked:
            answer = tb.call("set_checklists", one) if isinstance(one, dict) else {"ok": False}
            if answer["ok"]:
                done.append(one)
        if asked:  # also when nothing was taken: the page goes back to what is kept
            self._told_lists = None
            self._safely(self._send_lists, tb)
        return done

    # ---- internals ----
    def _send_lists(self, tb: CadToolbox) -> None:
        if self._told_lists is tb._lists:
            return
        lists = {t: {"columns": tb._columns(t), "done": tb._done(t)} for t in COLUMNS}
        body = {"session": os.getpid(), "lists": lists}
        self._request("POST", "/lists", json.dumps(body).encode())
        self._told_lists = tb._lists

    @staticmethod
    def _safely(fn: Any, *args: Any) -> Any:
        try:
            return fn(*args)
        except Exception as e:
            print(f"ingeniforge viewer: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            return None

    def _request(self, method: str, path: str, body: bytes | None = None) -> dict[str, Any]:
        conn = http.client.HTTPConnection(HOST, self.port, timeout=5)
        try:
            conn.request(
                method, path, body, {"X-Ingeniforge": "1", "X-Cadagent": "1"} if body else {}
            )  # OLD_APP
            answer = conn.getresponse()
            data = answer.read()
            if answer.status != 200:
                raise RuntimeError(f"{method} {path}: HTTP {answer.status}")
            return json.loads(data)
        finally:
            conn.close()

    def _running(self) -> bool:
        return self._version() is not None

    def _version(self) -> int | None:
        """How many times the viewer received our model, None if it is not running."""
        try:
            state = self._request("GET", f"/version?s={os.getpid()}")
        except OSError:
            return None
        if state.get("app") not in (APP, OLD_APP):
            raise RuntimeError(f"port {self.port} is used by another program")
        self.api = state.get("api", 0)  # 0: too old to be told to stop
        return state["version"]

    def _ensure(self) -> None:
        with self._lock:
            if self._running():
                if self.api >= API or not self.autostart or not self.api:
                    return
                self._request("POST", "/stop", b'{"session": 0}')
                for _ in range(50):
                    time.sleep(0.1)
                    if not self._running():
                        break
            if not self.autostart:
                raise RuntimeError(f"no viewer at {self.url}")
            subprocess.Popen(
                [sys.executable, "-m", "ingeniforge.viewer.server", "--port", str(self.port)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,  # stdout belongs to the MCP protocol
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),  # Windows
            )
            for _ in range(50):
                time.sleep(0.1)
                if self._running():
                    return
            raise RuntimeError(f"the viewer did not start at {self.url}")

    def _update(self, tb: CadToolbox, tool: str, collisions: list | None = None) -> bool:
        shapes = {name: tb.session.get(name) for name in tb.session.names}
        placed, nodes = self._instances(tb)
        of = {i["part"]: i["of"] for i in placed if i["part"] != i["of"]}  # variants
        shapes |= {name: tb._shape(name) for name in of}
        same = self._shown is not None and list(shapes) == list(self._shown)
        same = same and all(shapes[n] is self._shown[n] for n in shapes)
        params = tb._parameter_rows() if tb._params else {}
        same = (
            same
            and self._bar == len(tb._waiting)
            and self._project == tb.project
            and self._words[0] is tb._materials
            and self._words[1] is tb._about
            and self._words[2] is tb._looks
            and self._words[3] is tb._circuit
            and self._words[4] is tb._routed
            and self._words[5] is tb._around
            and self._words[6] is tb._configs
            and (self._placed, self._nodes, self._params) == (placed, nodes, params)
        )
        if same and self._version():  # 0 or None: the viewer was restarted, send again
            if self._listed:
                self._send_lists(tb)
            return True
        if not (shapes or params or tb._circuit["wires"]) and self._shown is None:
            return False
        self._meshes = {n: m for n, m in self._meshes.items() if m[0] is shapes.get(n)}
        for name, shape in shapes.items():
            if name not in self._meshes:
                faces = [f"F{i}" for i in range(len(faces_of(shape)))]
                edges = [f"E{i}" for i in range(len(edges_of(shape)))]
                if tb.named:
                    index = tb._names(name)
                    faces, edges = index.face_names, index.edge_names
                self._meshes[name] = (shape, part_mesh(shape, faces, edges))
        model = {
            "session": os.getpid(),
            "project": tb.project,
            "step": len(tb.session.history),
            "waiting": len(tb._waiting),
            "tool": tool,
            "time": time.strftime("%H:%M:%S"),
            "parts": [{"name": n, "of": of.get(n), **self._meshes[n][1]} for n in shapes],
            "instances": placed,
            "nodes": nodes,
            "collisions": collisions or [],  # after a move by hand
            "linked": self._linked(tb),
            "parameters": params,
            "materials": tb._material_rows() if tb._materials else [],
            "about": tb._about,
            "looks": self._looks(tb, of),
            "wiring": self._wiring(tb),
            "surroundings": tb._around,
            "configurations": [{"name": n, **c} for n, c in tb._configs.items()],
            "refused": self._refused,
        }
        self._ensure()
        self._request("POST", "/model", json.dumps(model).encode())
        self._shown, self._bar, self._project = shapes, len(tb._waiting), tb.project
        self._placed, self._nodes, self._params = placed, nodes, params
        self._words = (tb._materials, tb._about, tb._looks, tb._circuit, tb._routed,
                       tb._around, tb._configs)  # fmt: skip
        self._last, self._told_lists = model, None
        had, self._listed = self._listed, bool(tb._materials or tb._circuit["wires"])
        if had or self._listed:
            self._send_lists(tb)
        return True

    def _wiring(self, tb: CadToolbox) -> dict[str, Any] | None:
        """Diagram and wires. A problem here must not hide the model."""
        return self._safely(lambda: tb._wiring(quick=True)) if tb.electronics else None

    @staticmethod
    def _looks(tb: CadToolbox, of: dict[str, str]) -> dict[str, Any]:
        """Real colours. of: {variant: its part}."""
        if not tb.assembly:
            return {}
        now = tb._appearance()
        shown = {**{p: p for p in tb.session.names}, **of}
        faces = {m: tb._faces_of_model(now, p, m) for m, p in shown.items()}
        return {
            "parts": {m: now["parts"][p] for m, p in shown.items()},
            "instances": now["instances"],
            "faces": {m: f for m, f in faces.items() if f},
        }

    @staticmethod
    def _linked(tb: CadToolbox) -> list[dict[str, Any]]:
        """For each motion that others follow (loops, gears): the values they take, so that the
        page moves them without a solver."""
        if not tb.assembly or tb._waiting or not tb._links_now:
            return []
        out, tops = [], tb._assembly()
        nodes = tb._nodes(tops)
        for m, _ in tb._linkages(tops):
            for i in m.set:
                name, motion = key = m.keys[i]
                drive = tb._drive(tops, key)
                turns = UNITS[motion] == "deg"
                wanted = nodes[name].free[motion].get("limits") or (
                    [drive.now - 180, drive.now + 180]
                    if turns
                    else [drive.now - 500, drive.now + 500]
                )
                lo, hi = drive.reach(*wanted)
                whole = turns and hi - lo > 359.99 and m.closed_after_a_turn(i)
                out.append({"name": name, "motion": motion, "whole": whole, **drive.table(lo, hi)})
        return out

    @staticmethod
    def _instances(tb: CadToolbox) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """The assembly, if there is one. What is drawn: which part, and where (4 x 4, column by
        column). And the tree: instances and what they hold, what carries each and how."""
        if not tb.assembly or tb._waiting:  # half replayed: the workshop only
            return [], []
        groups, placed = tb._groups(), tb._assembly()
        drawn = [
            {"name": q.name, "part": q.model, "of": q.part, "at": q.matrix()}
            for p in placed for q in tb._leaves(p).values()
        ]  # fmt: skip
        nodes = [
            {
                "name": q.name,
                "group": q.part if q.part in groups else None,
                "part": q.model,
                "on": q.on,
                "joint": q.joint,
                "free": q.free,
                "along": {k: [float(x) for x in d] for k, d in q.along.items()},
                "center": None if q.center is None else [float(x) for x in q.center],
                "pitch": q.pitch,
            }
            for q in tb._nodes(placed).values()
        ]
        return drawn, nodes
