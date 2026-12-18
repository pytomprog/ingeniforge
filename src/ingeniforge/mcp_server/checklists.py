"""What the user has done in real life: boxes to tick for each wire, each thing to buy and each
part to make, with columns of their own.

Ticked in the 3D view most of the time (viewer/), kept with the model (files.py): the same boxes in
another browser, or another day. Beside the history: `undo` does not untick a box.
Mixed into CadToolbox (see tools.py).
"""

from __future__ import annotations

from typing import Any

from ingeniforge.kernel.errors import CadError

# Columns at the start. The page translates these names; others are the words of the user.
COLUMNS = {"wires": ["connected"], "buy": ["ordered", "received"], "make": ["file ready", "made"]}
MAX_COLUMNS = 8
MAX_NAME = 30
Ticks = dict[str, dict[str, list[str]]]  # table: row: columns ticked


def good_lists(given: Any) -> bool:
    """Can it be used? (a save is a file, it may hold anything)"""

    def names(x: Any) -> bool:
        return isinstance(x, list) and all(isinstance(c, str) for c in x)

    if not isinstance(given, dict) or not {*given} <= {"columns", "done"}:
        return False
    columns, done = given.get("columns", {}), given.get("done", {})
    if not isinstance(columns, dict) or not isinstance(done, dict):
        return False
    return (
        {*columns, *done} <= {*COLUMNS}
        and all(names(c) and len(c) <= MAX_COLUMNS for c in columns.values())
        and all(isinstance(r, dict) and all(names(c) for c in r.values()) for r in done.values())
    )


class ChecklistOps:
    """Mixin for CadToolbox (uses self._lists: replaced, never modified)."""

    def _register_checklists(self) -> None:
        tables = {t: {"type": "array", "items": {"type": "string"}, "maxItems": MAX_COLUMNS}
                  for t in COLUMNS}  # fmt: skip
        rows = {
            t: {"type": "object", "additionalProperties": {
                "type": "object", "additionalProperties": {"type": "boolean"}}}
            for t in COLUMNS
        }  # fmt: skip
        self._add("set_checklists",
          "What the user has really done: boxes to tick for each wire (`wires`), each line of"
          " set_materials to buy or already owned (`buy`) and to make (`make`). The user ticks"
          " them in the 3D view and can add columns. Without argument, reports what is left."
          " Tick a box only when the user says it is done.",
          {"columns": {"type": "object", "additionalProperties": False, "properties": tables,
                       "description": "All the columns of a table, in order: {'wires':"
                       " ['connected', 'cut to length', 'labelled']}. A column left out is"
                       " removed with its ticks."},
           "tick": {"type": "object", "additionalProperties": False, "properties": rows,
                    "description": "{'buy': {'motor': {'ordered': true}}, 'wires':"
                    " {'battery.+>switch.1': {'connected': true}}}. A wire: '<from>><to>', or its"
                    " number."}},
          [], self.t_set_checklists)  # fmt: skip

    def t_set_checklists(self, columns: dict[str, list[str]] | None = None,
                         tick: dict[str, dict[str, dict[str, bool]]] | None = None
                         ) -> dict:  # fmt: skip
        was = self._lists
        try:
            for table, names in (columns or {}).items():
                self._set_columns(table, names)
            for table, rows in (tick or {}).items():
                for row, boxes in rows.items():
                    for column, on in boxes.items():
                        self._tick(table, row, column, on)
        except CadError:
            self._lists = was
            raise
        out = {}
        for table, keys in self._listed().items():
            if not keys:
                continue
            done, names = self._done(table), self._columns(table)
            left = {c: [k for k in keys if c not in done.get(k, [])] for c in names}
            out[table] = {"rows": len(keys), "columns": names,
                          "left": {c: k for c, k in left.items() if k}}  # fmt: skip
        return {"lists": out} if out else {"note": "No list yet: see set_materials, connect_pins."}

    # ---- internals ----
    def _columns(self, table: str) -> list[str]:
        return self._lists.get("columns", {}).get(table, COLUMNS[table])

    def _done(self, table: str) -> dict[str, list[str]]:
        return self._lists.get("done", {}).get(table, {})

    def _listed(self) -> dict[str, list[str]]:
        """The rows of each table now."""
        rows = self._materials
        return {
            "wires": [f"{w['from']}>{w['to']}" for w in self._circuit["wires"]],
            "buy": [k for k, r in rows.items() if r["status"] != "make"],
            "make": [k for k, r in rows.items() if r["status"] == "make"],
        }

    def _set_columns(self, table: str, names: list[str]) -> None:
        names = [" ".join(n.split()) for n in names]
        if bad := [n for n in names if not n or len(n) > MAX_NAME or not n.isprintable()]:
            raise CadError(f"{bad[0]!r} cannot name a column.", f"1 to {MAX_NAME} characters.")
        if len({n.lower() for n in names}) < len(names):
            raise CadError(f"{table}: two columns have the same name.", "Change one of them.")
        if len(names) > MAX_COLUMNS:
            raise CadError(f"{table}: more than {MAX_COLUMNS} columns.", "Remove some.")
        done = {r: [c for c in cs if c in names] for r, cs in self._done(table).items()}
        self._lists = {
            "columns": {**self._lists.get("columns", {}), table: names},
            "done": {**self._lists.get("done", {}), table: {r: c for r, c in done.items() if c}},
        }

    def _tick(self, table: str, row: str, column: str, on: bool) -> None:
        keys = self._listed()[table]
        if table == "wires" and row.isdigit() and 1 <= int(row) <= len(keys):
            row = keys[int(row) - 1]
        if row not in keys:
            raise CadError(f"No row {row!r} in {table!r}.", f"Rows: {keys}.")
        if column not in self._columns(table):
            raise CadError(f"No column {column!r} in {table!r}.",
                           f"Columns: {self._columns(table)}.")  # fmt: skip
        now = self._done(table)
        ticked = [c for c in now.get(row, []) if c != column] + ([column] if on else [])
        rows = {**{r: c for r, c in now.items() if r != row}, **({row: ticked} if ticked else {})}
        self._lists = {
            "columns": self._lists.get("columns", {}),
            "done": {**self._lists.get("done", {}), table: rows},
        }
