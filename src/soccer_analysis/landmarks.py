"""Pitch landmarks and line drawings in metres, for any pitch size (calibration tool, overlays).

Coordinates as everywhere in this project (calibration.py): x = 0..length along the touchlines
(x = 0 is the LEFT goal line as seen from the camera), y = 0..width across (y = 0 is the FAR
touchline, y = width the NEAR one, closest to the camera).

Only the outer size changes between pitches. The markings inside have fixed sizes in the Laws of
the Game (penalty area 16.5 m deep and 40.32 m wide, goal area 5.5 m x 18.32 m, goal 7.32 m,
penalty spot 11 m, centre circle and penalty arc radius 9.15 m), so a youth or high-school pitch
with full-size markings just needs its length and width. Our own code (Apache-2.0).
"""

from __future__ import annotations

import math

import numpy as np

BOX_DEPTH, BOX_HALF = 16.5, 20.16          # penalty area
GOAL_AREA_DEPTH, GOAL_AREA_HALF = 5.5, 9.16
POST_HALF = 3.66                           # goal: 7.32 m between the posts
SPOT = 11.0                                # penalty spot from the goal line
RADIUS = 9.15                              # centre circle and penalty arc
ARC_DY = math.sqrt(RADIUS ** 2 - (BOX_DEPTH - SPOT) ** 2)   # where the arc meets the penalty area line


def landmarks(length: float = 105.0, width: float = 68.0) -> list[dict]:
    """Clickable points: id, name (for people), group, x, y (metres)."""
    L, W, c = float(length), float(width), float(width) / 2
    out = [
        ("corner_far_left", "Corner flag, far left", "Corners", 0, 0),
        ("corner_far_right", "Corner flag, far right", "Corners", L, 0),
        ("corner_near_left", "Corner flag, near left", "Corners", 0, W),
        ("corner_near_right", "Corner flag, near right", "Corners", L, W),
        ("halfway_far", "Halfway line meets far touchline", "Halfway line", L / 2, 0),
        ("halfway_near", "Halfway line meets near touchline", "Halfway line", L / 2, W),
        ("centre_spot", "Centre spot", "Halfway line", L / 2, c),
        ("circle_far", "Centre circle meets halfway line, far side", "Halfway line", L / 2, c - RADIUS),
        ("circle_near", "Centre circle meets halfway line, near side", "Halfway line", L / 2, c + RADIUS),
        ("circle_left", "Centre circle, leftmost point", "Halfway line", L / 2 - RADIUS, c),
        ("circle_right", "Centre circle, rightmost point", "Halfway line", L / 2 + RADIUS, c),
    ]
    for side, x0, d in (("left", 0.0, 1.0), ("right", L, -1.0)):
        S = side.capitalize()
        g = f"{S} end"
        out += [
            (f"box_{side}_goalline_far", f"{S} penalty area meets goal line, far side", g, x0, c - BOX_HALF),
            (f"box_{side}_goalline_near", f"{S} penalty area meets goal line, near side", g, x0, c + BOX_HALF),
            (f"box_{side}_corner_far", f"{S} penalty area corner, far side", g, x0 + d * BOX_DEPTH, c - BOX_HALF),
            (f"box_{side}_corner_near", f"{S} penalty area corner, near side", g, x0 + d * BOX_DEPTH, c + BOX_HALF),
            (f"arc_{side}_far", f"{S} penalty arc meets penalty area line, far side", g, x0 + d * BOX_DEPTH, c - ARC_DY),
            (f"arc_{side}_near", f"{S} penalty arc meets penalty area line, near side", g, x0 + d * BOX_DEPTH, c + ARC_DY),
            (f"spot_{side}", f"{S} penalty spot", g, x0 + d * SPOT, c),
            (f"goalarea_{side}_goalline_far", f"{S} goal area meets goal line, far side", g, x0, c - GOAL_AREA_HALF),
            (f"goalarea_{side}_goalline_near", f"{S} goal area meets goal line, near side", g, x0, c + GOAL_AREA_HALF),
            (f"goalarea_{side}_corner_far", f"{S} goal area corner, far side", g, x0 + d * GOAL_AREA_DEPTH, c - GOAL_AREA_HALF),
            (f"goalarea_{side}_corner_near", f"{S} goal area corner, near side", g, x0 + d * GOAL_AREA_DEPTH, c + GOAL_AREA_HALF),
            (f"post_{side}_far", f"{S} goal: far post (on the ground)", g, x0, c - POST_HALF),
            (f"post_{side}_near", f"{S} goal: near post (on the ground)", g, x0, c + POST_HALF),
        ]
    return [{"id": i, "name": n, "group": g, "x": round(float(x), 3), "y": round(float(y), 3)} for i, n, g, x, y in out]


def lines(length: float = 105.0, width: float = 68.0) -> list[dict]:
    """Straight pitch lines the user can click anywhere along (where exactly along the line isn't
    known): id, name, group, axis ("x": the line has a fixed x, "y": a fixed y), value, lo..hi
    (the line's extent along the other axis), metres."""
    L, W, c = float(length), float(width), float(width) / 2
    out = [
        ("line_far_touchline", "Far touchline", "Outer lines", "y", 0, 0, L),
        ("line_near_touchline", "Near touchline", "Outer lines", "y", W, 0, L),
        ("line_left_goalline", "Left goal line", "Outer lines", "x", 0, 0, W),
        ("line_right_goalline", "Right goal line", "Outer lines", "x", L, 0, W),
        ("line_halfway", "Halfway line", "Outer lines", "x", L / 2, 0, W),
    ]
    for side, x0, d in (("left", 0.0, 1.0), ("right", L, -1.0)):
        S = side.capitalize()
        bx = x0 + d * BOX_DEPTH
        out += [
            (f"line_box_{side}_front", f"{S} penalty area: front line (parallel to the goal line)", f"{S} end", "x", bx,
             c - BOX_HALF, c + BOX_HALF),
            (f"line_box_{side}_far", f"{S} penalty area: far side line", f"{S} end", "y", c - BOX_HALF, min(x0, bx), max(x0, bx)),
            (f"line_box_{side}_near", f"{S} penalty area: near side line", f"{S} end", "y", c + BOX_HALF, min(x0, bx), max(x0, bx)),
        ]
    return [{"id": i, "name": n, "group": g, "axis": a, "value": round(float(v), 3), "lo": round(float(lo), 3),
             "hi": round(float(hi), 3)} for i, n, g, a, v, lo, hi in out]


def _segment(a, b, step):
    n = max(int(math.hypot(b[0] - a[0], b[1] - a[1]) / step), 1)
    return [(a[0] + (b[0] - a[0]) * t / n, a[1] + (b[1] - a[1]) * t / n) for t in range(n + 1)]


def _arc(cx, cy, r, a0, a1, step):
    n = max(int(abs(a1 - a0) * r / step), 8)
    return [(cx + r * math.cos(a0 + (a1 - a0) * t / n), cy + r * math.sin(a0 + (a1 - a0) * t / n)) for t in range(n + 1)]


def pitch_lines(length: float = 105.0, width: float = 68.0, step: float = 0.5) -> list[np.ndarray]:
    """The pitch markings as polylines in metres (points every `step` m), for drawing overlays."""
    L, W, c = float(length), float(width), float(width) / 2
    lines = [
        _segment((0, 0), (L, 0), step), _segment((L, 0), (L, W), step),
        _segment((L, W), (0, W), step), _segment((0, W), (0, 0), step),
        _segment((L / 2, 0), (L / 2, W), step),
        _arc(L / 2, c, RADIUS, 0, 2 * math.pi, step),
        _arc(L / 2, c, 0.25, 0, 2 * math.pi, 0.1),
    ]
    ang = math.acos((BOX_DEPTH - SPOT) / RADIUS)
    for x0, d in ((0.0, 1.0), (L, -1.0)):
        bx, gx, sx = x0 + d * BOX_DEPTH, x0 + d * GOAL_AREA_DEPTH, x0 + d * SPOT
        lines += [
            _segment((x0, c - BOX_HALF), (bx, c - BOX_HALF), step) + _segment((bx, c - BOX_HALF), (bx, c + BOX_HALF), step)[1:]
            + _segment((bx, c + BOX_HALF), (x0, c + BOX_HALF), step)[1:],
            _segment((x0, c - GOAL_AREA_HALF), (gx, c - GOAL_AREA_HALF), step)
            + _segment((gx, c - GOAL_AREA_HALF), (gx, c + GOAL_AREA_HALF), step)[1:]
            + _segment((gx, c + GOAL_AREA_HALF), (x0, c + GOAL_AREA_HALF), step)[1:],
            _arc(sx, c, RADIUS, -ang, ang, step) if d > 0 else _arc(sx, c, RADIUS, math.pi - ang, math.pi + ang, step),
            _arc(sx, c, 0.25, 0, 2 * math.pi, 0.1),
        ]
    return [np.asarray(line, dtype=np.float64) for line in lines]
