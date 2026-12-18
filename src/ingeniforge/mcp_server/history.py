"""Changes to the order of the steps: delete, move, rename, and the insertion point.

Like edit_step, each tool replays the steps that follow on the new geometry, and is all or
nothing: if a step cannot be replayed, the model is unchanged and the message lists the
steps in the way. Step numbers used by other steps (`feature_step`) are updated.

The insertion point works like the rollback bar of CAD software: moved back after step k, the
later steps wait, the model is the one of step k, and new steps go there one after the other.
Moved to the end, it replays the waiting steps. They are numbered as in `history`: k + 1...

`undo` right after one of these tools, or after edit_step, takes the whole change back.

Mixed into CadToolbox (see tools.py).
"""

from __future__ import annotations

import copy
import re
import secrets
from collections.abc import Callable
from typing import Any

from ingeniforge.kernel.errors import CadError
from ingeniforge.mcp_server.editing import Call, _has_ids
from ingeniforge.mcp_server.loops import LINKS, REFS
from ingeniforge.mcp_server.named import FEATURE_RE
from ingeniforge.mcp_server.relations import walk_refs
from ingeniforge.naming.topo import get_names

# Tools that change the history instead of adding a step to it.
HISTORY_TOOLS = ("undo", "revert_to", "edit_step", "delete_step", "move_step",
                 "set_insert_point", "rename", "load_model", "move_to_part",
                 "set_parameters")  # fmt: skip
PART_ARGS = ("part", "tool_part", "source", "copy_as")
REF_ARGS = ("edges", "faces", "on_face", "edge_filter", "face_filter")
STEP = {"type": "integer", "minimum": 1}
MAX_DEPENDENTS = 12


def _rename_refs(value: Any, old: str, new: str) -> Any:
    """Face and edge references with feature `old` called `new`: 'old.top/x.side', 'p.2.old.top'."""
    if isinstance(value, str):
        return re.sub(rf"(^|/|:|\.\d+\.){re.escape(old)}(?=[./#]|$)", rf"\g<1>{new}", value)
    if isinstance(value, list):
        return [_rename_refs(v, old, new) for v in value]
    if isinstance(value, dict):
        keys = ("name", "feature", "between", "on_face")
        return {k: _rename_refs(v, old, new) if k in keys else v for k, v in value.items()}
    return value


def _joint_refs(joint: dict[str, Any], change: Callable[[str], str]) -> dict[str, Any]:
    """A joint with the faces it names changed."""
    return {k: [change(x) for x in v] if k in REFS else v for k, v in joint.items()}


def _link_ref(ref: str, path: Callable[[str], str]) -> str:
    """'unit_1:arm.angle' with its part renamed by path('unit_1:arm:')."""
    name, dot, motion = ref.partition(".")
    return f"{path(f'{name}:')[:-1]}{dot}{motion}"


def _link_refs(link: dict[str, Any], change: Callable[[str], str],
               names: bool = True) -> dict[str, Any]:  # fmt: skip
    """A loop or linked motion of a group. names: the parts themselves are renamed."""
    out = dict(link)
    if "joint" in link:
        out["joint"] = _joint_refs(link["joint"], change)
    for k in ("driver", "follower"):
        if names and k in link:
            out[k] = _link_ref(link[k], change)
    return out


class HistoryOps:
    """Mixin for CadToolbox (uses self._add, self._run, self._live_calls, self._freeze)."""

    def _register_history(self) -> None:
        a = self._add
        a("delete_step",
          "Remove earlier steps (see `history`) and replay the others: to take out a feature"
          " without rebuilding what came after. If other steps need them (a fillet on the removed"
          " boss, say) nothing changes: they are listed with a `confirm` code. Call again with the"
          " same steps and that code to remove them all, if this is what the user wants. Later"
          " steps are renumbered; `undo` brings everything back.",
          {"steps": {"type": "array", "items": STEP, "minItems": 1},
           "confirm": {"type": "string", "description": "Code given by the refused call."}},
          ["steps"], self.t_delete_step, True)  # fmt: skip
        a("move_step",
          "Change the order of the steps: put `step` right after step `after` (0 = first) and"
          " replay. Example: a hole filled by a rib added later is cut again if the hole is moved"
          " after the rib. Nothing changes if a step cannot be replayed in the new order."
          " Steps are renumbered.",
          {"step": STEP, "after": {"type": "integer", "minimum": 0}},
          ["step", "after"], self.t_move_step, True)  # fmt: skip
        if self.assembly:  # not in the evaluated variants
            a("move_to_part",
              "Take features out of a part and make them another part, or add them to it: to"
              " separate a shaft from its motor, say. `steps`: the steps of these features, all on"
              " the same part. The first one must add material if the part `to` is new. Nothing is"
              " redrawn: sizes, names and places stay, and the other steps that refer to the moved"
              " faces follow. Nothing changes if a step cannot be replayed. (To cut one body in"
              " two with a plane instead: cut_by_plane.)",
              {"steps": {"type": "array", "items": STEP, "minItems": 1},
               "to": {"type": "string", "description": "Part that receives them, new or not."}},
              ["steps", "to"], self.t_move_to_part, True)  # fmt: skip
        a("set_insert_point",
          "Move the insertion point, like the rollback bar of CAD software. `after`: a step number"
          " (0 = before the first) or 'end'. The later steps wait, every tool sees the model as it"
          " was after that step, and the next modelling calls are inserted there, one after the"
          " other. Then call it with 'end' to replay the waiting steps. Use it to add what was"
          " forgotten (ribs before the fillets) instead of undoing and redoing the rest.",
          {"after": {"anyOf": [{"type": "integer", "minimum": 0}, {"type": "string"}],
                     "description": "Step number (0 = before the first) or 'end'."}},
          ["after"], self.t_set_insert_point, True)  # fmt: skip
        what = (
            "a part, or a feature with its faces ('hole_1' to 'bore')" if self.named else "a part"
        )
        props = {"part": {"type": "string", "description": "Current name of the part to rename."},
                 "feature": {"type": "string", "description": "Current name of the feature."},
                 "to": {"type": "string", "description": "New name."}}  # fmt: skip
        if not self.named:
            del props["feature"]
        a("rename", f"Rename {what}. Earlier and later steps follow.", props,
          ["to"] if self.named else ["part", "to"], self.t_rename, True)  # fmt: skip

    # ---- undo of a change of the history ----
    def _remember(self, tool: str, state: tuple) -> None:
        """After a successful change: `undo` can restore the state before it."""
        self._edits.append((tool, state, self.session.history, self._waiting))

    def _undo_edit(self) -> dict | None:
        if not self._edits:
            return None
        tool, state, after, waiting = self._edits[-1][:4]
        now = self.session.history
        if len(now) != len(after) or any(a is not b for a, b in zip(now, after, strict=True)):
            return None
        if waiting is not self._waiting:
            return None
        self._edits.pop()
        self._restore(state)
        return {
            "undone": f"the whole {tool} change; the steps are as they were before it",
            "step": len(self.session.history),
            "parts": self.session.names,
        }

    # ---- insertion point ----
    def _waiting_calls(self) -> list[tuple[int, Call]]:
        """Steps after the insertion point, numbered from the current end of the history."""
        shift = len(self.session.history) - self._floor
        if not shift:
            return self._waiting

        def moved(s: int) -> int:
            return s + shift if s > self._floor else s

        out = []
        for s, c in self._waiting:
            args = dict(c.args)
            if args.get("feature_step"):
                args["feature_step"] = moved(args["feature_step"])
            filled = [(p, moved(k)) for p, k in c.filled]
            out.append((s + shift, Call(c.rec, c.tool, args, c.feature, filled)))
        return out

    def _insertion_note(self) -> dict[str, Any]:
        n = len(self.session.history)
        return {
            "after_step": n,
            "waiting_steps": len(self._waiting),
            "note": f"The model shown is the one of step {n}; new steps go here. When done:"
            " set_insert_point('end').",
        }

    def _not_while_waiting(self, what: str) -> None:
        if self._waiting:
            raise CadError(
                f"{what} is not possible while {len(self._waiting)} later step(s) wait after the"
                " insertion point.",
                "Call set_insert_point('end') first.",
            )

    def _stay_after_insertion(self, step: int) -> None:
        if self._waiting and step < self._floor:
            raise CadError(
                f"Step {self._floor} is just before the insertion point: going further back would"
                " pull the ground from under the waiting steps.",
                "Move the insertion point instead: set_insert_point(<step>) or 'end'.",
            )

    def t_set_insert_point(self, after: int | str) -> dict:
        here, waiting = len(self.session.history), self._waiting_calls()
        total = here + len(waiting)
        if isinstance(after, str):
            if after != "end" and not after.isdigit():
                raise CadError(f"Bad insertion point {after!r}.", "Give a step number or 'end'.")
            after = total if after == "end" else int(after)
        if after > total:
            raise CadError(f"Step {after} does not exist.", f"Valid: 0 to {total}, or 'end'.")
        if after == here:
            raise CadError(f"The insertion point is already after step {here}"
                           + ("." if waiting else ", the last one."),
                           "New steps are added there.")  # fmt: skip
        if after < here:
            live = self._live_calls()
            back = [(s, live[s]) for s in range(after + 1, here + 1)]
            self.session.revert_to(after)
            self._waiting, self._floor = [*back, *waiting], after
            return {
                "step": after,
                "parts": {p: self._compact(self.session.get(p)) for p in self.session.names},
                "waiting": [{"step": s, "tool": c.tool, "feature": c.feature or c.args.get("part")}
                            for s, c in self._waiting],
            }  # fmt: skip
        n = after - here
        out = self._replay("set_insert_point", waiting[:n], {s: s for s in range(1, here + 1)},
                           here, waiting=(waiting[n:], after))  # fmt: skip
        return {"replayed_steps": [s for s, _ in waiting[:n]],
                **{k: out[k] for k in ("step", "parts", "warnings")}}  # fmt: skip

    def _drop_waiting(self, gone: set[int]) -> dict:
        """delete_step on steps that wait: nothing to replay yet."""
        state, now, kept = self._freeze(), {}, []
        here = len(self.session.history)
        for s, c in self._waiting_calls():
            if s not in gone:
                now[s] = here + len(kept) + 1
                kept.append((s, c))

        def new(s: int) -> int:
            return s if s <= here else now.get(s, 0)  # 0: deleted

        self._waiting = [
            (now[s], Call(c.rec, c.tool, {**c.args, **({"feature_step": new(c.args["feature_step"])}
                          if c.args.get("feature_step") else {})}, c.feature,
                          [(p, new(k)) for p, k in c.filled if new(k)]))
            for s, c in kept
        ]  # fmt: skip
        self._floor = here
        self._remember("delete_step", state)
        return {"deleted_steps": sorted(gone), "step": here,
                "renumbered": {str(a): b for a, b in now.items() if a != b}}  # fmt: skip

    # ---- delete, move, rename ----
    def t_delete_step(self, steps: list[int], confirm: str | None = None) -> dict:
        gone = set(steps)
        if self._waiting and gone <= {s for s, _ in self._waiting_calls()}:
            return self._drop_waiting(gone)
        self._not_while_waiting("Deleting a step before the insertion point")
        live = self._steps(steps)
        if confirm is not None:
            asked = self._to_confirm
            same = (
                asked is not None and asked[0] == confirm and asked[1] == gone
                and len(asked[2]) == len(self.session.history)
                and all(a is b for a, b in zip(asked[2], self.session.history, strict=True))
            )  # fmt: skip
            if not same:
                raise CadError(
                    "This confirmation code is not valid: it only works for the same steps, while"
                    " the model has not changed.",
                    "Call delete_step without `confirm` to see what depends on these steps now.",
                )
        order = [s for s in live if s not in gone]
        out = self._reorder("delete_step", order, min(gone), gone=gone,
                            skip_failing=confirm is not None)  # fmt: skip
        self._to_confirm = None
        return {"deleted_steps": sorted(gone | set(out.pop("skipped"))), **out}

    def t_move_step(self, step: int, after: int) -> dict:
        self._not_while_waiting("Moving a step")
        live = self._steps([step])
        if after and after not in live:
            raise CadError(f"Step {after} does not exist.", f"Valid: 0 to {len(live)}.")
        if after in (step, step - 1):
            raise CadError(f"Step {step} is already there.",
                           "`after` is the step it must follow, 0 = first place.")  # fmt: skip
        order = [s for s in live if s != step]
        order.insert(order.index(after) + 1 if after else 0, step)
        out = self._reorder("move_step", order, min(step, after + 1))
        out.pop("skipped")
        return {"moved_step": step, "is_now_step": order.index(step) + 1, **out}

    def t_move_to_part(self, steps: list[int], to: str) -> dict:
        self._not_while_waiting("Moving features to another part")
        live, moved = self._steps(steps), sorted(set(steps))
        sources = {live[s].args.get("part") for s in moved if live[s].tool != "create_sketch"}
        if len(sources) != 1:
            raise CadError(f"These steps are on several parts: {sorted(map(str, sources))}.",
                           "Move the features of one part at a time.")  # fmt: skip
        (source,) = sources
        for s in moved:
            if live[s].tool in (*LINKS, "add_instance", "create_group", "create_sketch", "combine",
                                "move_part", "rotate_part", "delete_part"):  # fmt: skip
                raise CadError(f"Step {s} ({live[s].tool}) is not a feature of a part.",
                               "Give the steps that add, cut or finish material.")  # fmt: skip
        if source == to:
            raise CadError(f"These steps are already on {to!r}.")
        first, names = moved[0], {live[s].feature for s in moved} - {None}
        made = min((s for s, c in live.items() if c.rec.part == to), default=None)
        if made is not None and made > first:
            raise CadError(f"The part {to!r} is made at step {made}, after step {first}.",
                           f"Move it first: move_step(step={made}, after={first - 1}), or give a"
                           " new name.")  # fmt: skip
        new_part = made is None
        if new_part and live[first].args.get("mode") not in ("add", "new"):
            raise CadError(
                f"Step {first} ({live[first].tool}) adds no material: it cannot start"
                f" the new part {to!r}.",
                "Begin with the step that makes the body.",
            )
        if not new_part and live[first].args.get("mode") == "new":
            raise CadError(f"Step {first} starts the part {source!r}: it cannot join {to!r}.",
                           "To join two parts: combine. To change a name: rename.")  # fmt: skip
        of = {id(live[s]): s for s in live}

        def change(call: Call) -> Call:
            s, args = of[id(call)], dict(call.args)
            was = args.get("part")
            now = to if s in moved else was
            if s in moved:
                args = self._qualified(args, was) if self._params and was else args
                args["part"] = to
                if s == first and new_part:
                    args["mode"] = "new"

            def follow(ref: str) -> str:
                owner, sep, face = ref.rpartition(":")
                owner = owner if sep else was
                if owner == source and re.split(r"[./#]", face)[0] in names:
                    owner = to
                return face if owner in (now, None) else f"{owner}:{face}"

            for k in ("at", "on_face"):
                if k in args:
                    args[k] = walk_refs(args[k], follow)
            if call.tool == "create_sketch" and was and ":" in str(args.get("on_face")):
                args["part"], args["on_face"] = args["on_face"].split(":")
            return Call(call.rec, call.tool, args, call.feature, call.filled)

        out = self._reorder("move_to_part", list(live), first, change=change)
        out.pop("skipped")
        out["parts"] = {p: self._compact(self.session.get(p)) for p in (source, to)
                        if p in self.session.names}  # fmt: skip
        return {"moved_steps": moved, "from": source, "to": to, **out}

    def t_rename(self, to: str, part: str | None = None, feature: str | None = None) -> dict:
        if (part is None) == (feature is None):
            raise CadError("Give either 'part' or 'feature', and the new name 'to'.")
        self._not_while_waiting("Renaming")
        live = self._steps([])
        if part is not None:
            self.session.get(part)
            if any(to == c.args.get(k) for c in live.values() for k in PART_ARGS) or any(
                to == c.args["name"]
                for c in live.values()
                if c.tool in ("add_instance", "create_group")
            ):
                raise CadError(f"The name {to!r} is already used in the history.",
                               "Pick another name.")  # fmt: skip
        else:
            names = [c.feature for c in live.values() if c.feature]
            head, _, inner = feature.partition(".")
            if inner and any(c.feature == head and c.tool == "import_model" for c in live.values()):
                to = self._new_inner_name(live, head, inner, to)
            elif feature not in names:
                raise CadError(f"No feature named {feature!r}.", f"Features: {names}.")
            else:
                self._new_feature("extrude_rectangle", to)  # checks the new name

        def change(call: Call) -> Call:
            args = dict(call.args)
            if part is not None:
                if call.tool == "create_group":
                    args["parts"] = [to if p == part else p for p in args["parts"]]

                def path(ref: str) -> str:  # 'support:base.top', 'unit_1:support:base.top'
                    return re.sub(rf"(^|:){re.escape(part)}(?=:)", rf"\g<1>{to}", ref)

                if "joint" in args:
                    args["joint"] = _joint_refs(args["joint"], path)
                if "joints" in args:
                    args["joints"] = {to if p == part else p: _joint_refs(j, path)
                                      for p, j in args["joints"].items()}  # fmt: skip
                if "parameters" in args:
                    args["parameters"] = {
                        re.sub(rf"^{re.escape(part)}\.", f"{to}.", k): v
                        for k, v in args["parameters"].items()
                    }
                for k in ("driver", "follower"):
                    if k in args:
                        args[k] = _link_ref(args[k], path)
                if "links" in args:
                    args["links"] = [_link_refs(x, path) for x in args["links"]]
                if "values" in args:
                    args["values"] = {path(f"{k}:")[:-1]: v for k, v in args["values"].items()}
                args |= {k: to for k in PART_ARGS if args.get(k) == part}
                for k in ("at", "on_face"):
                    if k in args:
                        args[k] = walk_refs(
                            args[k], lambda r: f"{to}:{r[len(part) + 1 :]}"
                            if r.startswith(f"{part}:") else r)  # fmt: skip
                return Call(call.rec, call.tool, args, call.feature, call.filled)
            if "at" in args:
                args["at"] = walk_refs(args["at"], lambda r: _rename_refs(r, feature, to))
            if "constraints" in args:  # 'bore.side' is a contour there, 'face:bore.side' a face
                args["constraints"] = walk_refs(
                    args["constraints"],
                    lambda r: _rename_refs(r, feature, to) if r.startswith("face:") else r,
                )
            if "joint" in args:
                args["joint"] = _joint_refs(args["joint"], lambda r: _rename_refs(r, feature, to))
            if "joints" in args:
                args["joints"] = {p: _joint_refs(j, lambda r: _rename_refs(r, feature, to))
                                  for p, j in args["joints"].items()}  # fmt: skip
            if "links" in args:
                args["links"] = [_link_refs(x, lambda r: _rename_refs(r, feature, to), False)
                                 for x in args["links"]]  # fmt: skip
            args |= {k: _rename_refs(args[k], feature, to) for k in REF_ARGS if k in args}
            if "." in feature and call.feature == feature.partition(".")[0]:
                change_ = [x.partition(".")[2] for x in (feature, to)]
                args["names"] = [*args.get("names", []), change_]
            name = to if call.feature == feature else call.feature
            return Call(call.rec, call.tool, args, name, call.filled)

        before = self._freeze()
        try:
            if part is not None and self._params:
                self._rename_part_params(part, to)
            self._reorder("rename", list(live), 1, change=change, state=before)
        except Exception:
            self._restore(before)
            raise
        if part is not None:
            self._rename_material(part, to)
            self._rename_around(part, to)
        self._rename_accepted(part, feature, to)
        self._rename_look(part, feature, to)
        return {"renamed": part or feature, "to": to, "step": len(self.session.history),
                "parts": self.session.names}  # fmt: skip

    def _new_inner_name(self, live: dict[int, Call], head: str, inner: str, to: str) -> str:
        """'body_1.fixing' for 'fixing', new name of 'body_1.holes_1' in an imported part."""
        part = next(c.rec.part for c in live.values() if c.feature == head)
        known = {n for ns in get_names(self._as_given(part)) or [] for n in ns}
        full = f"{head}.{inner}"
        if not any(n == full or n.startswith(f"{full}.") for n in known):
            known = sorted({n.rpartition(".")[0] if n.count(".") > 1 else n for n in known})
            raise CadError(f"Nothing is named {full!r} in {part!r}.", f"Names: {known[:40]}.")
        new = to.removeprefix(full.rpartition(".")[0] + ".")
        if not FEATURE_RE.match(new):
            raise CadError(f"Invalid name {to!r}.",
                           "Use lowercase letters, digits and '_', e.g. 'fixing'.")  # fmt: skip
        new = f"{full.rpartition('.')[0]}.{new}"
        if any(n == new or n.startswith(f"{new}.") for n in known):
            raise CadError(f"The name {new!r} is already used.", "Pick another name.")
        return new

    # ---- replay in another order ----
    def _steps(self, wanted: list[int]) -> dict[int, Call]:
        live = self._live_calls()
        unknown = sorted(set(wanted) - set(live))
        if unknown:
            raise CadError(f"Steps {unknown} do not exist.", f"Valid: 1 to {len(live)}."
                           if live else "The model is empty.")  # fmt: skip
        return live

    def _reorder(self, tool: str, order: list[int], first: int, *,
                 change: Callable[[Call], Call] | None = None, **kw: Any) -> dict:  # fmt: skip
        """Replay the old steps `order`; those before `first` are already in place."""
        live = self._live_calls()
        items = [(s, change(live[s]) if change else live[s]) for s in order[first - 1 :]]
        return self._replay(tool, items, {s: s for s in order[: first - 1]}, first - 1,
                            quiet=change is not None, **kw)  # fmt: skip

    def _replay(self, tool: str, items: list[tuple[int, Call]], now: dict[int, int], start: int, *,
                skip_failing: bool = False, gone: set[int] = frozenset(), quiet: bool = False,
                waiting: tuple[list, int] | None = None,
                state: tuple | None = None) -> dict:  # fmt: skip
        """Go back to step `start` and run `items` there. now: {old step: new step}, those in
        place to begin with. waiting: the steps that still wait afterwards. state: what to go back
        to, if something was changed before the call."""
        known = {p: [m for m in self._near_misses(p) or [] if not m.is_defect]
                 for p in self.session.names}  # fmt: skip
        state = state or self._freeze()
        old_parts = {p: self.session.get(p) for p in self.session.names}
        old = {p: (old_parts[p], self._near_misses(p) or []) for p in old_parts}
        failed: dict[int, str] = {}
        skipped: list[int] = []
        warnings: list[str] = []
        touched: set[str] = set()
        self._replaying = True
        try:
            self.session.revert_to(start)
            if waiting is not None:
                self._waiting, self._floor = waiting
            for s, call in items:
                held = len(self.session.history)
                try:
                    # blocked cuts already reported, if they still come before this step
                    self._told = [(p, now[c]) for p, c in call.filled if c in now]
                    out = self._run(call.tool, self._renumbered(call.args, now), call.feature)
                except Exception as e:
                    self._rollback(held)
                    cause = e.cause if isinstance(e, CadError) else f"{type(e).__name__}: {e}"
                    failed[s] = f"step {s} ({call.feature or call.tool}): {cause}"
                    continue
                now[s] = len(self.session.history)
                touched.add(self.session.history[-1].part)
                line = {} if quiet else self._replayed(now[s], call, False, out)
                warnings += [f"step {now[s]}: {w}" for w in line.get("warnings", [])]
            if failed and not skip_failing:
                raise self._blocked(tool, failed, gone, items, state[0][1])
            skipped = list(failed)
        except Exception:
            self._restore(state)
            raise
        finally:
            self._replaying, self._told = False, []
        self._remember(tool, state)
        parts = sorted(p for p in touched if p in self.session.names)
        if not quiet and waiting is None:
            warnings += self._contact_warnings(old_parts)
        final = [
            w for p in parts for w in self._state_warnings(p, None, known.get(p, []), old.get(p))
        ]
        return {
            "skipped": skipped,
            "step": len(self.session.history),
            "renumbered": {str(a): b for a, b in now.items() if a != b},
            "parts": {p: self._compact(self.session.get(p)) for p in parts},
            "warnings": final + warnings,
        }

    def _renumbered(self, args: dict[str, Any], now: dict[int, int]) -> dict[str, Any]:
        args = copy.deepcopy(args)
        args.pop("ids_step", None)  # a step number too, only meant for the first call
        if (s := args.get("feature_step")) is not None:
            if not s:
                raise CadError("it repeats a feature that was deleted.")
            if s not in now:
                raise CadError(f"it repeats the feature of step {s}, which is no longer before it.")
            args["feature_step"] = now[s]
        return args

    def _blocked(self, tool: str, failed: dict[int, str], gone: set[int],
                 items: list[tuple[int, Call]], state_history: list) -> CadError:  # fmt: skip
        listed = list(failed.values())
        if len(listed) > MAX_DEPENDENTS:
            listed = [*listed[:MAX_DEPENDENTS], f"... {len(failed)} in total"]
        cause = (
            f"Nothing was changed: {len(failed)} other step(s) cannot be replayed. "
            + "; ".join(listed)
        )
        if tool == "delete_step":
            code = secrets.token_hex(3)
            self._to_confirm = (code, set(gone), state_history)
            hint = (f"To delete steps {sorted(gone | set(failed))} together, call delete_step again"
                    f" with the same steps and confirm='{code}'. Or first edit_step the others so"
                    " that they do without it.")  # fmt: skip
        elif tool == "set_parameters":
            more = len(failed) - 1
            cause = "Nothing was changed, the parameters keep their values: "
            cause += next(iter(failed.values()))
            cause += f" ({more} later step(s) fail too.)" if more else ""
            hint = "Try another value, or edit_step this step first."
        elif tool == "move_step":
            hint = "A step must stay after those it uses (part, face, edge, sketch, feature_step)."
        elif tool == "set_insert_point":
            hint = (f"The insertion point stays where it is. Change or undo the new steps; or"
                    f" delete_step the waiting steps {sorted(failed)}, go to the end and remake"
                    " them.")  # fmt: skip
        else:
            hint = "edit_step or delete_step those first."
        if not self.named and any(_has_ids(c.args) for s, c in items if s in failed):
            hint += " Ids such as 'E7' may designate other entities after this change."
        return CadError(cause, hint)
