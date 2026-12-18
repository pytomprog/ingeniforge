"""References to faces and edges by name.

- face: 'base.top'. A name covers every piece of a split face; 'base.top#2' is the second
  one. Patterns: 'holes_1.*.side'. A feature alone ('base') means all its faces.
- edge: the meeting of two faces, 'base.top/hole_1.side', in any order; same patterns
  ('base/base': the edges between faces of base; 'base.top/*': all edges of that face).
F<i>/E<i> ids remain accepted.
"""

from __future__ import annotations

import difflib
import re
from collections import defaultdict
from fnmatch import fnmatchcase
from itertools import permutations

from build123d import Shape

from ingeniforge.kernel.cached import faces_of
from ingeniforge.kernel.errors import CadError
from ingeniforge.kernel.report import edge_face_map, edge_middles, face_middles
from ingeniforge.naming.topo import get_names

PIECE = re.compile(r"^(.*?)(?:#(\d+))?$")


def _order(points: list[tuple[int, tuple]]) -> list[int]:
    return [i for i, _ in sorted(points, key=lambda x: tuple(round(c, 3) for c in x[1]))]


class NameIndex:
    """Names of the faces and edges of one shape."""

    def __init__(self, shape: Shape, part: str):
        self.part = part
        self.faces = get_names(shape) or [(f"F{i}",) for i in range(len(faces_of(shape)))]
        faces, edges = face_middles(shape).tolist(), edge_middles(shape).tolist()
        owners, self.seams = edge_face_map(shape)
        self.owners = [[int(f[1:]) for f in o] for o in owners]
        groups: dict[str, list] = defaultdict(list)
        for i, names in enumerate(self.faces):
            groups[names[0]].append((i, tuple(faces[i])))
        self.face_names = self._display(groups, len(self.faces))
        groups = defaultdict(list)
        for i, o in enumerate(self.owners):
            if not self.seams[i] and o:
                pair = sorted(self.faces[f][0] for f in (o if len(o) > 1 else o * 2))
                if len(pair) > 2:  # bodies meeting along an edge only
                    pair = sorted(set(pair))
                groups["/".join(pair)].append((i, tuple(edges[i])))
        self.edge_names = self._display(groups, len(self.owners))
        self.edge_mid = {i: p for g in groups.values() for i, p in g}
        self.face_mid = [tuple(p) for p in faces]

    @staticmethod
    def _display(groups, n: int) -> list[str]:
        out = ["(seam)"] * n
        for name, members in groups.items():
            for k, i in enumerate(_order(members), 1):
                out[i] = name if len(members) == 1 else f"{name}#{k}"
        return out

    # ---- resolution --------------------------------------------------------------------
    def _match(self, pattern: str) -> set[int]:
        pats = (pattern, pattern + ".*")
        return {
            i for i, names in enumerate(self.faces)
            if any(fnmatchcase(n, p) for n in names for p in pats)
        }  # fmt: skip

    def _piece(self, found: list[int], points, k: str | None, ref: str) -> list[int]:
        if k is None:
            return sorted(found)
        order = _order([(i, points[i]) for i in found])
        if not 1 <= int(k) <= len(order):
            raise CadError(f"{ref!r} does not exist: there are {len(order)} such pieces.")
        return [order[int(k) - 1]]

    def find_faces(self, ref: str) -> list[int]:
        ref = self._strip(ref)
        if re.fullmatch(r"F\d+", ref):
            i = int(ref[1:])
            if i >= len(self.faces):
                raise CadError(f"{self.part!r} has no face {ref}.", "Use a face name.")
            return [i]
        name, k = PIECE.match(ref).groups()
        found = self._match(name)
        if not found:
            raise self._unknown(ref, "face", [n for ns in self.faces for n in ns])
        return self._piece(list(found), self.face_mid, k, ref)

    def find_edges(self, ref: str) -> list[int]:
        ref = self._strip(ref)
        if re.fullmatch(r"E\d+", ref):
            i = int(ref[1:])
            if i >= len(self.owners):
                raise CadError(f"{self.part!r} has no edge {ref}.", "Use an edge name.")
            return [i]
        body, k = PIECE.match(ref).groups()
        sides = [s.strip() for s in re.split(r"[/|&]", body)]
        if len(sides) != 2 or not all(sides):
            raise CadError(
                f"{ref!r} is not an edge reference.",
                "An edge is the meeting of two faces: 'base.top/hole_1.side'. All edges of a"
                " face: 'base.top/*'.",
            )
        a, b = (self._match(s) for s in sides)
        for side, hit in zip(sides, (a, b), strict=True):
            if not hit:
                raise self._unknown(side, "face", [n for ns in self.faces for n in ns])
        found = []
        for i, o in enumerate(self.owners):
            if self.seams[i] or not o:
                continue
            pairs = permutations(o, 2) if len(o) > 1 else [(o[0], o[0])]
            if any(f in a and g in b for f, g in pairs):
                found.append(i)
        if not found:
            near = sorted({self.edge_names[i] for i, o in enumerate(self.owners)
                           if not self.seams[i] and (set(o) & a or set(o) & b)})  # fmt: skip
            raise CadError(
                f"Faces {sides[0]!r} and {sides[1]!r} share no edge.",
                f"Edges around them: {near[:12]}.",
            )
        return self._piece(found, self.edge_mid, k, ref)

    def _strip(self, ref: str) -> str:
        ref = ref.strip()
        return ref[len(self.part) + 1 :] if ref.startswith(self.part + ":") else ref

    def _unknown(self, ref: str, kind: str, known: list[str]) -> CadError:
        known = list(dict.fromkeys(known))
        close = difflib.get_close_matches(ref, known, 6, 0.4) or known[:20]
        return CadError(f"No {kind} named {ref!r} in {self.part!r}.", f"Closest names: {close}.")

    # ---- stable form of a selection ------------------------------------------------------
    def stable(self, kind: str, refs: list[str]) -> list[str]:
        """Same selection with F<i>/E<i> replaced by names (what a replay can follow)."""
        shown = self.face_names if kind == "face" else self.edge_names
        find = self.find_faces if kind == "face" else self.find_edges
        ids = {i for r in refs if re.fullmatch(r"[FE]\d+", self._strip(r)) for i in find(r)}
        out = [r for r in refs if not re.fullmatch(r"[FE]\d+", self._strip(r))]
        for i in sorted(ids):
            whole = PIECE.match(shown[i]).group(1)
            name = whole if shown[i] != whole and set(find(whole)) <= ids else shown[i]
            if name not in out:
                out.append(name)
        return out
