"""Whole parts as lists of calls: how to make each one, then how to change it."""

import math


def cyl(mode, r, dist, d="+Z", c=(0, 0, 0), **kw):
    return ("extrude_circle", {"part": "p", "mode": mode, "base_center": list(c), "direction": d,
                               "radius": r, "distance": dist, **kw})  # fmt: skip


def rect(mode, c, size, dist, d="+Z", **kw):
    args = {"part": "p", "mode": mode, "base_center": list(c), "direction": d}
    return ("extrude_rectangle", {**args, "size": size, "distance": dist, **kw})


def hole(dia, d="-Z", **kw):
    return ("hole", {"part": "p", "direction": d, "diameter": dia, **kw})


def edges(tool, size, refs):
    key = "radius" if tool == "fillet" else "distance"
    return (tool, {"part": "p", key: size, "edges": refs})


def by_filter(tool, size, **flt):
    key = "radius" if tool == "fillet" else "distance"
    return (tool, {"part": "p", key: size, "edge_filter": flt})


def edit(**steps):
    return ("edit_step", {"edits": [{"step": int(k[1:]), "params": v} for k, v in steps.items()]})


CORNERS = [(x, y) for x in (-30, 30) for y in (-20, 20)]
RIB = {"plane": "XZ", "offset": 0, "start": [6, 6], "segments": [
    {"line_to": p} for p in ([48, 6], [48, 8], [8, 48], [6, 48])]}  # fmt: skip
SHAFT = {"plane": "XZ", "start": [0, 0], "segments": [
    {"line_to": p} for p in ([0, 10], [30, 10], [30, 15], [70, 15], [70, 10], [104, 10],
                             [104, 8.5], [107, 8.5], [107, 10], [110, 10], [110, 0])]}  # fmt: skip
SHAFT2 = {"plane": "XZ", "start": [0, 0], "segments": [
    {"line_to": p} for p in ([0, 10], [40, 10], [40, 15], [95, 15], [95, 10], [129, 10],
                             [129, 8.5], [132, 8.5], [132, 10], [135, 10], [135, 0])]}  # fmt: skip

V2 = {
    "V01": (
        [cyl("new", 25, 30, name="hub"),
         hole(16, on_face="hub.top", through=True, name="bore"),
         rect("cut", (5.15, 0, 0), {"x": 10.3, "y": 5}, 30, name="key"),
         edges("chamfer", 1, ["hub.top/hub.side"])],
        edit(s2={"diameter": 22}, s3={"size": {"x": 13.3}, "base_center": [6.65, 0, 0]}),
    ),
    "V02": (
        [rect("new", (0, 0, 0), {"x": 80, "y": 60}, 30, name="box"),
         edges("fillet", 4, ["box.left/box.front", "box.left/box.back", "box.right/box.front",
                             "box.right/box.back"]),
         rect("cut", (0, 0, 3), {"x": 74, "y": 54}, 60, name="cavity"),
         *(cyl("add", 4, 23, c=(x, y, 0), on_face="cavity.bottom", name=f"boss_{i}")
           for i, (x, y) in enumerate(CORNERS)),
         *(hole(3, on_face=f"boss_{i}.top", depth=10) for i in range(4))],
        edit(s1={"distance": 45}, s4={"distance": 38}, s5={"distance": 38}, s6={"distance": 38},
             s7={"distance": 38}),
    ),
    "V03": (
        [cyl("new", 50, 12, name="disc"),
         hole(30, on_face="disc.top", through=True, name="bore"),
         ("hole_circle", {"part": "p", "on_face": "disc.top", "pitch_diameter": 70, "count": 6,
                          "diameter": 9, "through": True, "name": "bolts"}),
         edges("chamfer", 1, ["disc.top/bolts"])],
        edit(s1={"distance": 18}, s3={"count": 8}),
    ),
    "V04": (
        [rect("new", (35, 0, 0), {"x": 70, "y": 50}, 8, name="base"),
         rect("add", (4, 0, 0), {"x": 8, "y": 50}, 60, name="wall"),
         edges("fillet", 5, ["base.top/wall.right"]),
         ("extrude_profile", {"part": "p", "mode": "add", "profile": RIB, "distance": 6,
                              "side": "symmetric", "name": "rib"}),
         *(h for y in (-15, 15) for h in (
             hole(7, on_face="base.top", entry_point=[55, y, 0], through=True),
             cyl("cut", 6, 3, "-Z", (55, y, 0), on_face="base.top"),
             # `through` would also cross what stands in front of the wall: fixed depth.
             hole(7, "-X", on_face="wall.right", entry_point=[0, y, 45], depth=8),
             cyl("cut", 6, 3, "-X", (0, y, 45), on_face="wall.right")))],
        edit(s1={"base_center": [47.5, 0, 0], "size": {"x": 95}},
             s5={"entry_point": [80, -15, 0]}, s6={"base_center": [80, -15, 0]},
             s9={"entry_point": [80, 15, 0]}, s10={"base_center": [80, 15, 0]}),
    ),
    "V05": (
        [("revolve_profile", {"part": "p", "mode": "new", "profile": SHAFT,
                              "axis_point": [0, 0, 0], "axis_direction": "+X", "name": "shaft"}),
         edges("chamfer", 1, ["shaft.seg_10/shaft.seg_11"]),
         rect("cut", (10, 0, 8), {"x": 20, "y": 30}, 10, name="flat"),
         hole(6, "+Y", entry_point=[50, 0, 0], through=True)],
        edit(s1={"profile": SHAFT2}, s4={"entry_point": [67.5, 0, 0]}),
    ),
}  # fmt: skip


def slot(name, x):
    return {"name": name, "path": {"start": [x - 5, -10], "segments": [
        {"line_to": [x - 5, 10]}, {"arc_to": [x + 5, 10], "through": [x, 15]},
        {"line_to": [x + 5, -10]}, {"arc_to": [x - 5, -10], "through": [x, -15]}]}}  # fmt: skip


def sketch(name, contours, **where):
    return ("create_sketch", {"name": name, "contours": contours, **where})


def extrude(mode, shape, distance, **kw):
    return ("extrude_sketch", {"part": "p", "mode": mode, "sketch": shape, "distance": distance,
                               **kw})  # fmt: skip


def wedge(low):
    return {"plane": "XZ", "start": [0, 0], "segments": [
        {"line_to": p} for p in ([80, 0], [80, low], [0, low + 60])]}  # fmt: skip


def elbow(l1):
    s = 40 * math.sqrt(0.5)
    return {"start": [0, 0, 0], "segments": [
        {"line_to": [0, 0, l1]},
        {"arc_to": [40, 0, l1 + 40], "through": [40 - s, 0, l1 + s]},
        {"line_to": [70, 0, l1 + 40]}]}  # fmt: skip


def sweep(mode, l1, r, **kw):
    return ("sweep", {"part": "p", "mode": mode, "path": elbow(l1),
                      "section": {"circle": {"radius": r}}, **kw})  # fmt: skip


def bolts(**kw):
    return ("hole_circle", {"part": "p", "pitch_diameter": 44, "count": 4, "diameter": 7,
                            "depth": 8, **kw})  # fmt: skip


CORNERS_3 = ["{0}.left/{0}.front", "{0}.left/{0}.back", "{0}.right/{0}.front", "{0}.right/{0}.back"]
HOLES_3 = [slot("slot_a", -32), slot("slot_b", 32), {"name": "bore", "circle": {"radius": 15}}]
HOLES2 = [slot("slot_a", -47), slot("slot_b", 47), HOLES_3[2]]
PAD = [{"rectangle": {"size": [30, 24]}}]
DOWN = [-0.6, 0, -0.8]
FINS = [rect("add", (8, 0, 6), {"x": 4, "y": 30}, 24),
        ("linear_pattern", {"part": "p", "feature_step": 3, "direction": "+X", "count": 7,
                            "spacing": 12}),
        rect("cut", (44, 0, 20), {"x": 100, "y": 10}, 20)]  # fmt: skip
FINS2 = {"s1": {"base_center": [56, 0, 0], "size": {"x": 112}}, "s3": {"distance": 30},
         "s4": {"count": 9}, "s5": {"base_center": [56, 0, 26], "size": {"x": 120}}}  # fmt: skip
SINK = rect("new", (44, 0, 0), {"x": 88, "y": 50}, 6, name="base")


def fork(named):
    shank = {"name": "shank"} if named else {}
    rim = edges("chamfer", 1.5, ["shank.bottom/shank.side"])
    return [cyl("new", 10, 40, c=(0, 0, -40), **shank),
            rim if named else by_filter("chamfer", 1.5, type="circle", extreme="min_z"),
            rect("add", (0, 0, 0), {"x": 30, "y": 36}, 45),
            cyl("add", 15, 36, "+Y", (0, -18, 45)),
            rect("cut", (0, 0, 12), {"x": 40, "y": 20}, 60),
            hole(12, "+Y", entry_point=[0, -18, 45], through=True)]  # fmt: skip


FORK2 = edit(s3={"size": {"y": 46}, "distance": 55},
             s4={"base_center": [0, -23, 55], "distance": 46},
             s5={"size": {"y": 30}, "distance": 70}, s6={"entry_point": [0, -23, 55]})  # fmt: skip

V3 = {
    ("B4", "W01"): (
        [rect("new", (0, 0, 0), {"x": 90, "y": 60}, 10, name="plate"),
         edges("fillet", 10, [e.format("plate") for e in CORNERS_3]),
         sketch("cuts", HOLES_3, part="p", on_face="plate.top"), extrude("cut", "cuts", 10)],
        edit(s1={"size": {"x": 120}, "distance": 14}, s3={"contours": HOLES2},
             s4={"distance": 14})),
    ("B3", "W01"): (
        [rect("new", (0, 0, 0), {"x": 90, "y": 60}, 10), by_filter("fillet", 10, parallel_to="+Z"),
         sketch("cuts", HOLES_3, plane="XY", offset=0), extrude("cut", "cuts", 10)],
        edit(s1={"size": {"x": 120}, "distance": 14}, s3={"contours": HOLES2},
             s4={"distance": 14})),
    ("B4", "W02"): (
        [("extrude_profile", {"part": "p", "mode": "new", "profile": wedge(10), "distance": 50,
                              "side": "symmetric", "name": "wedge"}),
         sketch("pad_shape", PAD, part="p", on_face="wedge.seg_3"),
         extrude("add", "pad_shape", 8, name="pad"),
         hole(10, DOWN, entry_point=[44.8, 0, 46.4], depth=20)],
        edit(s1={"profile": wedge(25), "distance": 70}, s4={"entry_point": [44.8, 0, 61.4]})),
    ("B3", "W02"): (
        [("extrude_profile", {"part": "p", "mode": "new", "profile": wedge(10), "distance": 50,
                              "side": "symmetric"}),
         sketch("pad_shape", PAD, origin=[40, 0, 40], normal=[0.6, 0, 0.8]),
         extrude("add", "pad_shape", 8),
         hole(10, DOWN, entry_point=[44.8, 0, 46.4], depth=20)],
        edit(s1={"profile": wedge(25), "distance": 70}, s2={"origin": [40, 0, 55]},
             s4={"entry_point": [44.8, 0, 61.4]})),
    ("B4", "W03"): (fork(True), FORK2),
    ("B3", "W03"): (fork(False), FORK2),
    ("B4", "W04"): (
        [sweep("new", 40, 15, name="pipe"), cyl("add", 30, 8, name="foot"),
         cyl("add", 30, 8, "-X", (70, 0, 80), name="outlet"), sweep("cut", 40, 11),
         bolts(on_face="foot.bottom", center=[0, 0, 0]),
         bolts(center=[70, 0, 80], axis="-X")],
        edit(s1={"path": elbow(65)}, s3={"base_center": [70, 0, 105]},
             s4={"path": elbow(65), "section": {"circle": {"radius": 12}}},
             s6={"center": [70, 0, 105]})),
    ("B3", "W04"): (
        [sweep("new", 40, 15), cyl("add", 30, 8), cyl("add", 30, 8, "-X", (70, 0, 80)),
         sweep("cut", 40, 11), bolts(center=[0, 0, 0], axis="+Z"),
         bolts(center=[70, 0, 80], axis="-X")],
        edit(s1={"path": elbow(65)}, s3={"base_center": [70, 0, 105]},
             s4={"path": elbow(65), "section": {"circle": {"radius": 12}}},
             s6={"center": [70, 0, 105]})),
    ("B4", "W05"): (
        [SINK, edges("fillet", 4, [e.format("base") for e in CORNERS_3]), *FINS,
         *(hole(5, on_face="base.bottom", entry_point=[x, y, 0], depth=6, direction="+Z")
           for x in (8, 80) for y in (-20, 20))],
        edit(**FINS2, s8={"entry_point": [104, -20, 0]}, s9={"entry_point": [104, 20, 0]})),
    ("B3", "W05"): (
        [rect("new", (44, 0, 0), {"x": 88, "y": 50}, 6), by_filter("fillet", 4, parallel_to="+Z"),
         *FINS, *(hole(5, "+Z", entry_point=[x, y, 0], depth=6) for x in (8, 80)
                  for y in (-20, 20))],
        edit(**FINS2, s8={"entry_point": [104, -20, 0]}, s9={"entry_point": [104, 20, 0]})),
}  # fmt: skip
