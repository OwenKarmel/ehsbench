"""Threaded neck and cap for the B601 bottle task: one definition for every simulator.

Right-hand single-start thread, 28-400 style. Both parts are watertight triangle meshes in metres, made for
SDF collision (PhysX SDF meshes, as Isaac Lab's Factory nut-and-bolt tasks use). With real thread geometry the
cap screws by contact alone: turning it anticlockwise (seen from above) walks it up the neck by PITCH per turn,
and once its thread clears the top of the neck's thread it is free and lifts off. No scripted release.

Frames
  neck: the bottle frame (origin at the bottle's bottom centre, +z up).
  cap:  origin at the cap's top centre, the skirt hanging down to z = -CAP_H.

Seated (tight) the cap's frame is at z = Z_LIP + CAP_TOP_T in the bottle frame, and its thread overlaps the
neck's over ENGAGED_TURNS turns: it comes free after that many anticlockwise turns.
"""
from __future__ import annotations

import math

import numpy as np

PITCH = 0.00423              # 6 threads per inch
DEPTH = 0.0012               # radial height of each thread
FLANK, CREST = 0.10, 0.36    # thread form, as fractions of the pitch: ridge 56% of it (0.52 mm total axial play)
RADIAL_CLEARANCE = 0.00025   # between each crest and the opposite root
ENGAGED_TURNS = 1.73          # nominal thread overlap; the run-outs make the cap come free after ~1.25 turns (release_turns())

# neck (bottle frame)
Z_NECK = 0.126               # top of the shoulder, where the neck starts
Z_LIP = 0.146                # top of the neck
NECK_ROOT = 0.0125           # neck thread root radius
NECK_CREST = NECK_ROOT + DEPTH

# cap (cap frame)
CAP_R = 0.0158               # outer radius, ribs included
CAP_H = 0.0195
CAP_TOP_T = 0.0025
CAP_ROOT = NECK_CREST + RADIAL_CLEARANCE   # the cap thread's root (the skirt's inner wall)
CAP_CREST = NECK_ROOT + RADIAL_CLEARANCE   # the cap thread's crest

SEATED_Z = Z_LIP + CAP_TOP_T      # cap frame height in the bottle frame when tight
CAP_THREAD_BOTTOM = -CAP_H + 0.0008                     # cap frame: the lowest point of the cap thread
CAP_THREAD_TOP = CAP_THREAD_BOTTOM + 0.0075
# The neck's thread ends where the seated cap's lowest thread is ENGAGED_TURNS turns below it.
NECK_THREAD_TOP = SEATED_Z + CAP_THREAD_BOTTOM + ENGAGED_TURNS * PITCH
NECK_THREAD_BOTTOM = Z_NECK + 0.0025
RUNOUT = 0.0012              # the thread fades out over this axial length at each end
SEATED_PLAY = 0.0001         # target: how far the seated cap lifts straight up before its thread bears
# Axial phase of the cap's ridge relative to the neck's when seated: centred in the neck's groove (0.5), then moved
# up until it sits SEATED_PLAY below the neck ridge above it, as in a cap screwed down onto the lip.
CAP_PHASE = 0.54          # solved numerically for SEATED_PLAY: 0.09 mm up, 0.43 mm down; 0.5 centres it (0.26 each way)

assert NECK_THREAD_TOP < Z_LIP - 0.001, "the neck thread must stop below the lip"
assert CAP_CREST > NECK_ROOT and CAP_ROOT > NECK_CREST and CAP_CREST < NECK_CREST


def _ridge(u: np.ndarray) -> np.ndarray:
    """Trapezoid thread form over one pitch (u in [0, 1)): 0 at the root, 1 at the crest."""
    flank, crest = FLANK, CREST
    u = np.mod(u, 1.0)
    rise = np.clip(u / flank, 0, 1)
    fall = np.clip((2 * flank + crest - u) / flank, 0, 1)
    return np.minimum(rise, fall)


def _fade(z: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((z - lo) / RUNOUT, 0, 1) * np.clip((hi - z) / RUNOUT, 0, 1)


def _helix_u(theta: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Axial phase of a right-hand thread: constant along the helix z = PITCH * theta / 2 pi."""
    return z / PITCH - theta / (2 * math.pi)


def _surface(radius_fn, z_values, segments):
    """Vertices of a surface r = radius_fn(theta, z) on a (z, theta) grid, row-major by z."""
    theta = 2 * math.pi * np.arange(segments) / segments
    tt, zz = np.meshgrid(theta, z_values)
    rr = radius_fn(tt, zz)
    return np.stack([rr * np.cos(tt), rr * np.sin(tt), zz], axis=-1).reshape(-1, 3)


def _grid_faces(rows, segments, offset, outward=True):
    faces = []
    for i in range(rows - 1):
        for k in range(segments):
            a = offset + i * segments + k
            b = offset + i * segments + (k + 1) % segments
            c, d = a + segments, b + segments
            faces += [(a, b, d), (a, d, c)] if outward else [(a, d, b), (a, c, d)]
    return faces


def _fan(center, ring_start, segments, up):
    faces = []
    for k in range(segments):
        a, b = ring_start + k, ring_start + (k + 1) % segments
        faces.append((center, a, b) if up else (center, b, a))
    return faces


def _disk(vertices, ring_start, segments, up, rings=8):
    """Close a flat ring with concentric rings of vertices down to a centre point. SDF contacts are sampled at
    mesh vertices, so a bare fan (vertices only on the rim) gives a flat face almost nothing to push with."""
    rim = np.array(vertices[ring_start:ring_start + segments])
    z = rim[0, 2]
    faces, outer = [], ring_start
    for scale in np.linspace(1, 0, rings + 1)[1:-1]:
        inner = len(vertices)
        vertices.extend((x * scale, y * scale, z) for x, y, _ in rim)
        faces += _strip(outer, inner, segments, flip=up)
        outer = inner
    centre = len(vertices)
    vertices.append((0.0, 0.0, z))
    return faces + _fan(centre, outer, segments, up)


def _strip(ring_a, ring_b, segments, flip=False):
    """Join two rings of equal size (an annulus or a wall)."""
    faces = []
    for k in range(segments):
        a0, a1 = ring_a + k, ring_a + (k + 1) % segments
        b0, b1 = ring_b + k, ring_b + (k + 1) % segments
        faces += [(a0, b1, a1), (a0, b0, b1)] if not flip else [(a0, a1, b1), (a0, b1, b0)]
    return faces


def neck_mesh(segments: int = 192, dz: float = PITCH / 24):
    """The threaded neck, a closed solid from Z_NECK to Z_LIP (bottle frame)."""
    z = np.arange(Z_NECK, Z_LIP + 1e-9, dz)
    z[-1] = Z_LIP

    def radius(tt, zz):
        return NECK_ROOT + DEPTH * _ridge(_helix_u(tt, zz)) * _fade(zz, NECK_THREAD_BOTTOM, NECK_THREAD_TOP)

    vertices = list(_surface(radius, z, segments))
    faces = _grid_faces(len(z), segments, 0)
    faces += _disk(vertices, 0, segments, up=False)
    faces += _disk(vertices, (len(z) - 1) * segments, segments, up=True, rings=16)   # the lip the cap seats on
    return np.array(vertices), np.array(faces)


def cap_mesh(segments: int = 192, dz: float = PITCH / 24):
    """The cap as a closed shell: outer wall, top, ceiling, threaded inner wall, bottom rim (cap frame)."""
    n = segments
    theta_offset = 0.0
    # Phase the cap's ridge into the neck's groove when seated: half a pitch from the neck's ridge.
    def inner(tt, zz):
        zb = zz + SEATED_Z  # in the bottle frame when seated
        ridge = _ridge(_helix_u(tt + theta_offset, zb) - CAP_PHASE)
        return CAP_ROOT - (CAP_ROOT - CAP_CREST) * ridge * _fade(zz, CAP_THREAD_BOTTOM, CAP_THREAD_TOP)

    z_in = np.arange(-CAP_H, -CAP_TOP_T + 1e-9, dz)
    z_in[-1] = -CAP_TOP_T
    vertices = list(_surface(inner, z_in, n))
    faces = _grid_faces(len(z_in), n, 0, outward=False)       # faces point inwards, towards the axis
    inner_bottom, inner_top = 0, (len(z_in) - 1) * n
    outer_z = np.array([-CAP_H, 0.0])
    outer_start = len(vertices)
    vertices += list(_surface(lambda tt, zz: np.full_like(tt, CAP_R), outer_z, n))
    faces += _grid_faces(2, n, outer_start, outward=True)
    faces += _disk(vertices, inner_top, n, up=False, rings=16)   # the ceiling, facing down onto the lip
    faces += _disk(vertices, outer_start + n, n, up=True)
    faces += _strip(inner_bottom, outer_start, n, flip=True)  # the bottom rim faces down
    return np.array(vertices), np.array(faces)


def spec() -> dict:
    """The thread as data, for task.json."""
    return {
        "type": "single-start right-hand thread; unscrews anticlockwise seen from above",
        "pitch": PITCH,
        "depth": DEPTH,
        "engaged_turns": ENGAGED_TURNS,
        "neck": {"root_radius": NECK_ROOT, "crest_radius": NECK_CREST, "z": [Z_NECK, Z_LIP],
                 "thread_z": [NECK_THREAD_BOTTOM, NECK_THREAD_TOP]},
        "cap": {"outer_radius": CAP_R, "height": CAP_H, "top_thickness": CAP_TOP_T,
                "root_radius": CAP_ROOT, "crest_radius": CAP_CREST,
                "thread_z_in_cap_frame": [CAP_THREAD_BOTTOM, CAP_THREAD_TOP]},
        "seated_cap_z_in_bottle_frame": SEATED_Z,
        "seated_axial_play": SEATED_PLAY,
        "release_turns": release_turns(),
        "release_rule": "geometric: the cap is free once its thread clears the neck's, after release_turns "
                        "anticlockwise turns from seated; no scripted release",
    }


def is_watertight(faces: np.ndarray) -> bool:
    """Every edge is shared by exactly two faces, once in each direction."""
    edges = {}
    for a, b, c in faces:
        for e in ((a, b), (b, c), (c, a)):
            edges[e] = edges.get(e, 0) + 1
    return all(count == 1 and edges.get((b, a)) == 1 for (a, b), count in edges.items())


def _clearance(turns: float, extra_rise: float, samples=(360, 400)) -> float:
    """Least radial gap between cap and neck thread with the cap `turns` up the helix plus `extra_rise`."""
    theta = np.linspace(0, 2 * math.pi, samples[0], endpoint=False)
    zc = np.linspace(-CAP_H, -CAP_TOP_T, samples[1])
    tt, zz = np.meshgrid(theta, zc)
    phi = 2 * math.pi * turns
    zb = zz + SEATED_Z + PITCH * turns + extra_rise
    neck = NECK_ROOT + DEPTH * _ridge(_helix_u(tt, zb)) * _fade(zb, NECK_THREAD_BOTTOM, NECK_THREAD_TOP)
    cap = CAP_ROOT - (CAP_ROOT - CAP_CREST) * _ridge(_helix_u(tt - phi, zz + SEATED_Z) - CAP_PHASE) \
        * _fade(zz, CAP_THREAD_BOTTOM, CAP_THREAD_TOP)
    return float((cap - neck).min())


def release_turns(step: float = 0.01) -> float:
    """Fewest anticlockwise turns after which the cap lifts straight off without its thread touching the neck's."""
    lifts = np.arange(0.0, Z_LIP - Z_NECK, 0.0001)
    turns = 0.0
    while turns < 3:
        if all(_clearance(turns, lift) > 0 for lift in lifts):
            return round(turns, 3)
        turns += step
    raise RuntimeError("the cap never comes free")


def _cylinder(radius: float, z0: float, z1: float, segments: int = 48):
    """A closed convex cylinder, for a convex-hull collider."""
    vertices = [(radius * math.cos(a), radius * math.sin(a), z) for z in (z0, z1)
                for a in 2 * math.pi * np.arange(segments) / segments]
    faces = _grid_faces(2, segments, 0)
    faces += _disk(vertices, 0, segments, up=False, rings=1)
    faces += _disk(vertices, segments, segments, up=True, rings=1)
    return np.array(vertices), np.array(faces)


# The seat. The lip and the cap's ceiling also meet as two convex disks, inside the neck and inside the cap's top:
# PhysX's SDF contacts alone let the flat lip sink about a millimetre into the ceiling under any snugging torque.
LIP_STOP = (NECK_ROOT - 0.0005, Z_LIP - 0.0015, Z_LIP)             # radius, z0, z1 in the bottle frame
CEILING_STOP = (CAP_ROOT - 0.0003, -CAP_TOP_T, -0.0005)            # radius, z0, z1 in the cap frame


def lip_stop_mesh():
    return _cylinder(*LIP_STOP)


def ceiling_stop_mesh():
    return _cylinder(*CEILING_STOP)
