"""Cut by a plane, draft, cross-section and wall thickness.

Mixed into CadToolbox (see tools.py).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from build123d import Face, Plane, Shape, Solid, Vector, Wire
from OCP.BRepOffsetAPI import BRepOffsetAPI_DraftAngle
from OCP.gp import gp_Dir, gp_Lin, gp_Pln, gp_Pnt
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopoDS import TopoDS

from ingeniforge.kernel.errors import CadError
from ingeniforge.kernel.measure import rnd, vec
from ingeniforge.kernel.render import _tessellate
from ingeniforge.mcp_server.advanced import P3, PLANES, to3d
from ingeniforge.naming.topo import fill, get_names, set_names

PLANE = {"type": "string", "enum": list(PLANES)}
OFFSET = {"type": "number", "description": "Position along the plane normal: Z for XY, Y for XZ,"
          " X for YZ (default 0)."}  # fmt: skip
SEEN_FROM = {"XY": "top", "XZ": "rear", "YZ": "right"}  # from the + side of the plane
RAYS_PER_FACE, RAYS = 24, 1500
EXACT_PAIRS = 400
FACING = -0.7  # cosine between the normals of two faces that bound a wall


def half_space(shape: Shape, origin: np.ndarray, normal: np.ndarray) -> Solid:
    """Box covering everything of `shape` on the + side of the plane."""
    box = shape.bounding_box()
    center = np.array(tuple(box.center()))
    o = center - ((center - origin) @ normal) * normal
    size = 2 * box.diagonal + 2 * abs((center - origin) @ normal) + 1
    return Solid.extrude(
        Face.make_rect(size, size, Plane(origin=tuple(o), z_dir=tuple(normal))),
        Vector(*(normal * size)),
    )


class ShapingOps:
    """Mixin for CadToolbox (uses self._add, self._apply, self._commit, self.session)."""

    def _register_shaping(self) -> None:
        from ingeniforge.mcp_server.tools import DIRECTION, IDS, PART

        a = self._add
        a("cut_by_plane",
          "Cut a part with an infinite plane and keep one side: trim, bevel a whole end, or split"
          " (copy the part first with move_part `copy_as` and vector [0, 0, 0], then keep the"
          " other side of the copy). Plane: `plane` + `offset`, or `origin` + `normal` for an"
          " inclined one. keep: 'positive' = the side the normal points to (+Z for XY, +Y for"
          " XZ, +X for YZ).",
          {"part": PART, "plane": PLANE, "offset": OFFSET, "origin": P3, "normal": DIRECTION,
           "keep": {"type": "string", "enum": ["positive", "negative"]}},
          ["part", "keep"], self.t_cut_by_plane, True)  # fmt: skip
        a("draft",
          "Tilt faces of a part by `angle` degrees, for moulding. They pivot where they cross the"
          " neutral plane (`plane` + `offset`), whose section does not change; going along"
          " its positive normal the part gets narrower (negative angle: wider). Faces: by ids"
          " (['F3']) or by `face_filter`, e.g. {'perpendicular_to': '+Z', 'type': 'plane'} for"
          " vertical walls. Do it before the fillets.",
          {"part": PART, "faces": IDS, "face_filter": {"type": "object"}, "plane": PLANE,
           "offset": OFFSET, "angle": {"type": "number", "minimum": -45, "maximum": 45}},
          ["part", "plane", "angle"], self.t_draft, True)  # fmt: skip
        a("section",
          "Cross-section of a part by a global plane: area, extent and holes of each region, and"
          " an image of the part cut open there. To check the inside: pocket depths, bores that"
          " meet, walls. Read-only.",
          {"part": PART, "plane": PLANE, "offset": OFFSET}, ["part", "plane"],
          self.t_section)  # fmt: skip
        a("wall_thickness",
          "Thinnest walls of a part: material between two faces that face away from each other,"
          " at their closest. Give `below` to list only walls thinner than that."
          " Read-only.",
          {"part": PART, "below": {"type": "number", "exclusiveMinimum": 0}}, ["part"],
          self.t_wall_thickness)  # fmt: skip

    def t_cut_by_plane(self, part: str, keep: str, plane: str | None = None,
                       offset: float | None = None, origin: list[float] | None = None,
                       normal: Any = None) -> dict:  # fmt: skip
        from ingeniforge.mcp_server.tools import unit

        if (plane is None) == (origin is None and normal is None) or (
            plane is None and (origin is None or normal is None or offset is not None)
        ):
            raise CadError("Give the plane either as 'plane' (+ 'offset') or as 'origin' +"
                           " 'normal'.")  # fmt: skip
        if plane is not None:
            o, n = to3d(plane, offset or 0.0, [0, 0]), np.eye(3)[PLANES[plane][2]]
            params = {"plane": plane, "offset": offset or 0.0, "keep": keep}
        else:
            o, n = np.array(origin, float), unit(normal, "normal")
            params = {"origin": origin, "normal": normal, "keep": keep}
        away = -n if keep == "positive" else n  # towards what is removed
        tool = half_space(self.session.get(part), o, away)
        out = self._apply(part, tool, "cut", "cut_by_plane", params, axis=away,
                          caps=("face", "far"))  # fmt: skip
        self._features.pop(out["step"], None)  # not a feature to repeat
        return out

    def t_draft(self, part: str, plane: str, angle: float, faces: list[str] | None = None,
                face_filter: dict | None = None, offset: float = 0.0,
                ids_step: int | None = None) -> dict:  # fmt: skip
        shape = self.session.get(part)
        if abs(angle) < 1e-6:
            raise CadError("A draft angle of 0 changes nothing.")
        if len(shape.solids()) > 1:
            raise CadError(f"{part!r} has several solids: draft works on one solid.")
        idx = self._faces_from(part, faces, face_filter, ids_step, "to tilt")
        all_faces, n = shape.faces(), np.eye(3)[PLANES[plane][2]]
        flat = [
            i for i in idx if all_faces[i].geom_type.name == "PLANE"
            and abs(np.array(tuple(all_faces[i].normal_at(all_faces[i].center()))) @ n) > 1 - 1e-6
        ]  # fmt: skip
        if flat:
            raise CadError(
                f"{[self._shown_face(part, i) for i in flat]} are parallel to the neutral plane:"
                " they cannot be tilted from it.",
                "Pick the walls only, e.g. face_filter={'perpendicular_to':"
                f" '+{'XYZ'[PLANES[plane][2]]}'}}.",
            )
        result = self._drafted(shape, [all_faces[i] for i in idx], n, n * offset, angle)
        names = [self._shown_face(part, i) for i in idx]
        out = self._commit(part, result, "draft",
                           {"plane": plane, "offset": offset, "angle": angle,
                            "faces": [f"F{i}" for i in idx]}, new=False)  # fmt: skip
        return {**out, "faces": names}

    def _drafted(self, shape: Shape, faces, n: np.ndarray, at: np.ndarray, angle: float) -> Shape:
        # Not Solid.draft: its history loses the tilted faces, hence their names.
        solid = shape.solids()[0]
        builder = BRepOffsetAPI_DraftAngle(solid.wrapped)
        pull = gp_Dir(*n)
        cause = "a face cannot be tilted"
        try:
            for f in faces:
                builder.Add(f.wrapped, pull, math.radians(angle), gp_Pln(gp_Pnt(*at), pull), True)
                if not builder.AddDone():
                    raise ValueError(cause)
            builder.Build()
            result = Solid(TopoDS.Solid(builder.Shape()))
        except Exception as e:
            raise CadError(
                f"Draft failed in the kernel ({e if str(e) == cause else type(e).__name__}).",
                "Use a smaller angle, select all the walls that touch each other, or draft before"
                " adding fillets and chamfers (move_step).",
            ) from None
        if self.named:
            index = {f: i for i, f in enumerate(result.faces())}
            names: list[tuple[str, ...]] = [()] * len(index)
            for f, own in zip(shape.faces(), get_names(shape), strict=True):
                i = index.get(Face(builder.ModifiedShape(f.wrapped)))
                if i is not None:
                    names[i] = own
            fill(set_names(result, names), self._feature or "draft", "face")
        return result

    def _shown_face(self, part: str, i: int) -> str:
        return self._names(part).face_names[i] if self.named else f"F{i}"

    def t_section(self, part: str, plane: str, offset: float = 0.0) -> dict:
        from ingeniforge.kernel.render import render_views

        shape = self.session.get(part)
        k = PLANES[plane][2]
        n, o = np.eye(3)[k], to3d(plane, offset, [0, 0])
        tool = half_space(shape, o, n)
        base = min(tool.faces(), key=lambda f: float(np.array(tuple(f.center())) @ n))
        hit = shape & base
        found = hit if isinstance(hit, list) else [hit] if hit is not None else []
        regions = [f for s in found for f in s.faces()]
        if not regions:
            box = shape.bounding_box()
            lo, hi = tuple(box.min)[k], tuple(box.max)[k]
            axis = "XYZ"[k]
            raise CadError(f"The plane {axis}={offset:g} does not cross any material of {part!r}.",
                           f"{part!r} goes from {axis}={lo:.4g} to {axis}={hi:.4g}.")  # fmt: skip
        rows = []
        for f in sorted(regions, key=lambda f: -f.area):
            box = f.bounding_box()
            holes = [self._outline(w) for w in f.inner_wires()]
            rows.append({"area": rnd(f.area, 3), "min": vec(box.min), "max": vec(box.max),
                         "outline": self._outline(f.outer_wire()), "holes": holes})  # fmt: skip
        out = {"part": part, "plane": f"{'XYZ'[k]} = {offset:g}",
               "area": rnd(sum(f.area for f in regions), 3), "regions": rows}  # fmt: skip
        below = shape - tool
        self._renders += 1
        if below is None or (isinstance(below, list) and not below):
            return out | {"views": [], "images": []}
        from ingeniforge.mcp_server.tools import as_shape

        seen = render_views(as_shape(below), self.workdir / f"render_{self._renders:03d}",
                            views=[SEEN_FROM[plane]], size=self.image_size,
                            labels="none")  # fmt: skip
        views = [{"file": str(r.file), "description": f"{part} cut at {out['plane']}: the side"
                  f" beyond the plane is removed, {r.to_dict()['description']}"}
                 for r in seen]  # fmt: skip
        return out | {"views": views, "images": [v["file"] for v in views]}

    @staticmethod
    def _outline(wire: Wire) -> dict[str, Any]:
        edges = wire.edges()
        if all(e.geom_type.name == "CIRCLE" for e in edges):
            c, r = edges[0].arc_center, edges[0].radius
            if all(abs(e.radius - r) < 1e-6 and (e.arc_center - c).length < 1e-6 for e in edges):
                return {"circle": {"center": vec(c), "radius": rnd(r, 4)}}
        box = wire.bounding_box()
        return {"edges": len(edges), "size": vec(box.size)}

    def t_wall_thickness(self, part: str, below: float | None = None) -> dict:
        shape = self.session.get(part)
        faces = shape.faces()
        finder = IntCurvesFace_ShapeIntersector()
        finder.Load(shape.wrapped, 1e-6)
        index = {f: i for i, f in enumerate(faces)}
        diagonal = shape.bounding_box().diagonal
        per_face = max(3, min(RAYS_PER_FACE, RAYS // len(faces)))
        walls: dict[tuple[int, int], tuple[float, np.ndarray]] = {}
        for i, face in enumerate(faces):
            pts, tri = _tessellate(face, diagonal * 2e-3, 0.3)
            a, b, c = (pts[tri[:, j]] for j in range(3))
            area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
            for t in np.argsort(-area)[:per_face]:
                p = (a[t] + b[t] + c[t]) / 3
                n = np.array(tuple(face.normal_at(tuple(p))))
                found = self._through_wall(finder, index, faces, p, n, diagonal, i)
                if found is None:
                    continue
                thick, j = found
                pair = (min(i, j), max(i, j))
                if pair not in walls or thick < walls[pair][0]:
                    walls[pair] = (thick, p)
        self._closest_walls(faces, walls, below)
        ranked = sorted(walls.items(), key=lambda w: w[1][0])
        if not ranked:
            return {"part": part, "walls": [], "note": "No pair of opposite faces was found."}
        shown = [w for w in ranked if below is None or w[1][0] < below - 1e-6][:8]
        return {
            "part": part,
            "min_thickness": rnd(ranked[0][1][0], 4),
            "walls": [{"thickness": rnd(t, 4), "at": vec(p),
                       "between": [self._shown_face(part, i) for i in pair]}
                      for pair, (t, p) in shown],
            "note": "Smallest distance between opposite faces; a wedge that thins out to an edge is"
            " not a wall (see check_validity for slivers).",
        }  # fmt: skip

    @staticmethod
    def _closest_walls(faces, walls, below: float | None) -> None:
        """Exact distance of the face pairs that can be thinner than what the rays found: rays
        miss the thinnest place between a bore and a side, for instance."""
        boxes = [f.bounding_box() for f in faces]
        lo = np.array([tuple(b.min) for b in boxes])
        hi = np.array([tuple(b.max) for b in boxes])
        a, b = np.triu_indices(len(faces), 1)
        gap = np.linalg.norm(np.maximum(0, np.maximum(lo[a] - hi[b], lo[b] - hi[a])), axis=1)
        known = min((t for t, _ in walls.values()), default=math.inf)
        for k in np.argsort(gap)[:EXACT_PAIRS]:
            if gap[k] > max(known, below or 0):
                break
            i, j = int(a[k]), int(b[k])
            pa, pb = (np.array(tuple(p)) for p in faces[i].closest_points(faces[j]))
            d = float(np.linalg.norm(pb - pa))
            if d < 1e-5 or ((i, j) in walls and d >= walls[i, j][0]):
                continue  # faces that touch have no wall between them
            way = (pb - pa) / d
            na = np.array(tuple(faces[i].normal_at(tuple(pa))))
            nb = np.array(tuple(faces[j].normal_at(tuple(pb))))
            if na @ way < FACING and nb @ way > -FACING:  # through material, not a gap
                walls[i, j] = (d, pa)
                known = min(known, d)

    @staticmethod
    def _through_wall(finder, index, faces, p, n, reach: float, i: int):
        """(thickness, opposite face) of the wall behind point p of face i, n pointing out."""
        line = gp_Lin(gp_Pnt(*p), gp_Dir(*(-n)))
        finder.Perform(line, -reach * 0.02, 2 * reach)
        hits = []
        for k in range(1, finder.NbPnt() + 1):
            hits.append((finder.WParameter(k), index.get(Face(finder.Face(k)))))
        hits.sort(key=lambda h: h[0])
        start = [w for w, f in hits if f == i]
        if not start:
            return None
        enter = min(start, key=abs)  # p is on a facet, slightly off a curved face
        for w, j in hits:
            if w > enter + 1e-5 and j is not None:
                q = p - w * n
                m = np.array(tuple(faces[j].normal_at(tuple(q))))
                return (w - enter, j) if m @ n < FACING else None
        return None
