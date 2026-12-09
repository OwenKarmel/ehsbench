"""Write ``measured_room.usda``: a bedroom with a white table and a dark wood dresser, built from boxes.

Dimensions come from tape-measured photos of the room (``photos/`` next to this file, kept out of git).
Frame ``R`` is the room frame: origin at the south-west floor corner, x east along the window-and-table
wall's normal, y north, z up, in meters.
The scene is static: every collidable box has a collider and no rigid body.

The SO-101 and B601 pickups can run on this room's table (``--scene room``, followers/arena_env.py). Keep
``TABLE_*`` there in step with the values here.

Run with Isaac Sim's or Arena's Python (``pxr`` is required)::

    <arena>/.venv/bin/python assets/scenes/measured_room/generate_measured_room_usd.py
"""

from __future__ import annotations

import argparse
import pathlib

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

# Room interior (measured approximately; the tape is 150 cm long, so walls were read in segments).
ROOM_X_M = 3.00
"""Interior east-west extent (north wall length)."""
ROOM_Y_M = 2.90
"""Interior north-south extent (west wall length)."""
CEILING_Z_M = 2.45
WALL_THICKNESS_M = 0.10

# North window (above the radiator vent, opposite the hallway door).
NORTH_WINDOW_X_M = (0.98, 1.78)
NORTH_WINDOW_Z_M = (1.00, 2.15)
# East window (above the table).
EAST_WINDOW_Y_M = (0.70, 1.50)
EAST_WINDOW_Z_M = (1.05, 2.15)
# South wall: closet door at the west end, hallway doorway next to it, dresser at the east end.
CLOSET_DOOR_X_M = (0.08, 0.84)
HALLWAY_DOOR_X_M = (1.00, 1.80)
DOOR_TOP_Z_M = 2.03

# Table: square white top on four legs, pushed against the east wall under the window.
TABLE_SIZE_XY_M = (0.88, 0.88)
TABLE_HEIGHT_M = 0.72
TABLE_TOP_THICKNESS_M = 0.03
TABLE_CENTER_XY_R = (ROOM_X_M - 0.01 - TABLE_SIZE_XY_M[0] / 2, 1.10)

# Dresser: dark wood chest of drawers against the south wall, front facing north into the room.
DRESSER_TOP_SIZE_XY_M = (1.10, 0.55)
DRESSER_HEIGHT_M = 0.95
DRESSER_CENTER_X_R = ROOM_X_M - 0.02 - DRESSER_TOP_SIZE_XY_M[0] / 2

COLORS = {
    "wall": (0.62, 0.64, 0.50),
    "hallway_wall": (0.80, 0.78, 0.72),
    "ceiling": (0.90, 0.90, 0.88),
    "floor": (0.62, 0.38, 0.20),
    "trim": (0.93, 0.93, 0.90),
    "glass": (0.08, 0.10, 0.14),
    "curtain": (0.36, 0.45, 0.50),
    "table": (0.92, 0.92, 0.90),
    "dresser": (0.17, 0.10, 0.07),
    "dresser_top": (0.13, 0.08, 0.06),
    "knob": (0.25, 0.17, 0.11),
    "brass": (0.72, 0.58, 0.30),
}


class RoomWriter:
    """Adds boxes with shared preview materials to a stage under one root prim."""

    def __init__(self, stage: Usd.Stage, root_path: str):
        self.stage = stage
        self.root_path = root_path
        self.materials: dict[str, UsdShade.Material] = {}
        for name, color in COLORS.items():
            self.materials[name] = self._make_material(name, color)

    def _make_material(self, name: str, color: tuple[float, float, float]) -> UsdShade.Material:
        material_path = f"{self.root_path}/Looks/{name}"
        material = UsdShade.Material.Define(self.stage, material_path)
        shader = UsdShade.Shader.Define(self.stage, f"{material_path}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        roughness = 0.15 if name == "glass" else 0.7
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        if name == "glass":
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.35)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return material

    def xform(self, path: str) -> str:
        """Define an Xform at ``root_path/path`` and return its full path."""
        full_path = f"{self.root_path}/{path}"
        UsdGeom.Xform.Define(self.stage, full_path)
        return full_path

    def box(
        self,
        path: str,
        min_xyz_R: tuple[float, float, float],
        max_xyz_R: tuple[float, float, float],
        material: str,
        collide: bool = True,
    ) -> UsdGeom.Cube:
        """Add an axis-aligned box spanning ``min_xyz_R`` to ``max_xyz_R`` in the room frame."""
        full_path = f"{self.root_path}/{path}"
        size = [hi - lo for lo, hi in zip(min_xyz_R, max_xyz_R)]
        assert all(s > 0 for s in size), f"Box '{path}' has non-positive size {size}"
        t_R_box = [(lo + hi) / 2 for lo, hi in zip(min_xyz_R, max_xyz_R)]
        cube = UsdGeom.Cube.Define(self.stage, full_path)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*t_R_box))
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        cube.CreateExtentAttr([(-0.5, -0.5, -0.5), (0.5, 0.5, 0.5)])
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(self.materials[material])
        if collide:
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        return cube

    def cylinder_z(
        self,
        path: str,
        center_xy_R: tuple[float, float],
        z_range_R: tuple[float, float],
        radius: float,
        material: str,
        collide: bool = False,
    ) -> UsdGeom.Cylinder:
        """Add a vertical cylinder in the room frame."""
        return self._cylinder(
            path,
            (*center_xy_R, (z_range_R[0] + z_range_R[1]) / 2),
            z_range_R[1] - z_range_R[0],
            radius,
            "Z",
            material,
            collide,
        )

    def cylinder_y(
        self,
        path: str,
        center_xyz_R: tuple[float, float, float],
        length: float,
        radius: float,
        material: str,
    ) -> UsdGeom.Cylinder:
        """Add a cylinder along the room's y axis, such as a drawer knob."""
        return self._cylinder(path, center_xyz_R, length, radius, "Y", material, collide=False)

    def knob_y(
        self, path: str, face_xyz_R: tuple[float, float, float], cap_radius: float, projection: float, material: str
    ) -> None:
        """Add a mushroom knob on a face looking along +y: a stem and a domed cap reaching ``projection`` out.

        Args:
            path: Prim path of the knob's Xform, relative to the root.
            face_xyz_R: Point on the face where the knob is mounted, in the room frame.
            cap_radius: Radius of the cap.
            projection: Distance from the face to the front of the cap.
            material: Name of the material in ``COLORS``.
        """
        x, face_y, z = face_xyz_R
        cap_half_depth = 0.4 * cap_radius
        stem_length = projection - cap_half_depth
        assert stem_length > 0, f"Knob '{path}' projects less than its cap's depth"
        self.xform(path)
        self.cylinder_y(f"{path}/Stem", (x, face_y + stem_length / 2, z), stem_length, 0.45 * cap_radius, material)
        cap = UsdGeom.Sphere.Define(self.stage, f"{self.root_path}/{path}/Cap")
        cap.CreateRadiusAttr(1.0)
        cap.CreateExtentAttr([(-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)])
        cap.AddTranslateOp().Set(Gf.Vec3d(x, face_y + stem_length, z))
        cap.AddScaleOp().Set(Gf.Vec3f(cap_radius, cap_half_depth, cap_radius))
        UsdShade.MaterialBindingAPI.Apply(cap.GetPrim()).Bind(self.materials[material])

    def _cylinder(self, path, center_xyz_R, height, radius, axis, material, collide) -> UsdGeom.Cylinder:
        full_path = f"{self.root_path}/{path}"
        cylinder = UsdGeom.Cylinder.Define(self.stage, full_path)
        cylinder.CreateHeightAttr(height)
        cylinder.CreateRadiusAttr(radius)
        cylinder.CreateAxisAttr(axis)
        cylinder.AddTranslateOp().Set(Gf.Vec3d(*center_xyz_R))
        UsdShade.MaterialBindingAPI.Apply(cylinder.GetPrim()).Bind(self.materials[material])
        if collide:
            UsdPhysics.CollisionAPI.Apply(cylinder.GetPrim())
        return cylinder


def add_shell(room: RoomWriter) -> None:
    """Add the floor, ceiling and four walls with their window and door openings."""
    t = WALL_THICKNESS_M
    x, y, h = ROOM_X_M, ROOM_Y_M, CEILING_Z_M
    room.xform("Shell")
    room.box("Floor", (-t, -t, -0.05), (x + t, y + t, 0.0), "floor")
    room.box("Shell/Ceiling", (-t, -t, h), (x + t, y + t, h + 0.05), "ceiling")

    # West wall: plain.
    room.box("Shell/WestWall", (-t, -t, 0.0), (0.0, y + t, h), "wall")

    # North wall with the north window opening.
    wx0, wx1 = NORTH_WINDOW_X_M
    wz0, wz1 = NORTH_WINDOW_Z_M
    room.box("Shell/NorthWall_West", (0.0, y, 0.0), (wx0, y + t, h), "wall")
    room.box("Shell/NorthWall_East", (wx1, y, 0.0), (x, y + t, h), "wall")
    room.box("Shell/NorthWall_BelowWindow", (wx0, y, 0.0), (wx1, y + t, wz0), "wall")
    room.box("Shell/NorthWall_AboveWindow", (wx0, y, wz1), (wx1, y + t, h), "wall")

    # East wall with the east window opening.
    wy0, wy1 = EAST_WINDOW_Y_M
    ez0, ez1 = EAST_WINDOW_Z_M
    room.box("Shell/EastWall_South", (x, -t, 0.0), (x + t, wy0, h), "wall")
    room.box("Shell/EastWall_North", (x, wy1, 0.0), (x + t, y + t, h), "wall")
    room.box("Shell/EastWall_BelowWindow", (x, wy0, 0.0), (x + t, wy1, ez0), "wall")
    room.box("Shell/EastWall_AboveWindow", (x, wy0, ez1), (x + t, wy1, h), "wall")

    # South wall with the hallway doorway opening; the closet door is a closed panel on the wall.
    hx0, hx1 = HALLWAY_DOOR_X_M
    room.box("Shell/SouthWall_West", (0.0, -t, 0.0), (hx0, 0.0, h), "wall")
    room.box("Shell/SouthWall_East", (hx1, -t, 0.0), (x, 0.0, h), "wall")
    room.box("Shell/SouthWall_AboveDoor", (hx0, -t, DOOR_TOP_Z_M), (hx1, 0.0, h), "wall")
    # A short hallway beyond the doorway (floor, side walls, end wall and ceiling), so the opening does not look
    # into the void.
    hall_x0, hall_x1, hall_y0 = hx0 - 0.5, hx1 + 0.5, -1.5
    room.box("Shell/HallwayFloor", (hall_x0, hall_y0, -0.05), (hall_x1, -t, 0.0), "floor")
    room.box("Shell/HallwayWall_West", (hall_x0 - t, hall_y0 - t, 0.0), (hall_x0, -t, h), "hallway_wall", collide=False)
    room.box("Shell/HallwayWall_East", (hall_x1, hall_y0 - t, 0.0), (hall_x1 + t, -t, h), "hallway_wall", collide=False)
    room.box("Shell/HallwayWall_End", (hall_x0, hall_y0 - t, 0.0), (hall_x1, hall_y0, h), "hallway_wall", collide=False)
    room.box(
        "Shell/HallwayCeiling", (hall_x0 - t, hall_y0 - t, h), (hall_x1 + t, -t, h + 0.05), "ceiling", collide=False
    )


def add_trim_and_fixtures(room: RoomWriter) -> None:
    """Add baseboards, door and window trim, windows, curtains and the ceiling light (visual only)."""
    x, y = ROOM_X_M, ROOM_Y_M
    base_h, base_d = 0.09, 0.012
    room.xform("Trim")
    room.box("Trim/Baseboard_West", (0.0, 0.0, 0.0), (base_d, y, base_h), "trim", collide=False)
    room.box("Trim/Baseboard_North", (0.0, y - base_d, 0.0), (x, y, base_h), "trim", collide=False)
    room.box("Trim/Baseboard_East", (x - base_d, 0.0, 0.0), (x, y, base_h), "trim", collide=False)
    room.box(
        "Trim/Baseboard_SouthWest", (0.0, 0.0, 0.0), (HALLWAY_DOOR_X_M[0] - 0.07, base_d, base_h), "trim", collide=False
    )
    room.box(
        "Trim/Baseboard_SouthEast", (HALLWAY_DOOR_X_M[1] + 0.07, 0.0, 0.0), (x, base_d, base_h), "trim", collide=False
    )

    # Closet door: a closed six-panel white door with casing.
    cx0, cx1 = CLOSET_DOOR_X_M
    door_face_y = 0.035
    room.box("Trim/ClosetDoor", (cx0, 0.0, 0.0), (cx1, door_face_y, DOOR_TOP_Z_M), "trim")
    stile, center_stile = 0.11, 0.10
    panel_w = (cx1 - cx0 - 2 * stile - center_stile) / 2
    panel_rows_z = {"Top": (1.64, 1.86), "Middle": (0.74, 1.54), "Bottom": (0.17, 0.58)}
    for row, (pz0, pz1) in panel_rows_z.items():
        for side, px0 in {"East": cx1 - stile - panel_w, "West": cx0 + stile}.items():
            room.box(
                f"Trim/ClosetDoor_Panel{row}{side}",
                (px0, door_face_y, pz0),
                (px0 + panel_w, door_face_y + 0.006, pz1),
                "trim",
                collide=False,
            )
    room.box("Trim/ClosetCasing_Left", (cx0 - 0.07, 0.0, 0.0), (cx0, 0.02, DOOR_TOP_Z_M + 0.07), "trim", collide=False)
    room.box("Trim/ClosetCasing_Right", (cx1, 0.0, 0.0), (cx1 + 0.07, 0.02, DOOR_TOP_Z_M + 0.07), "trim", collide=False)
    room.box("Trim/ClosetCasing_Top", (cx0, 0.0, DOOR_TOP_Z_M), (cx1, 0.02, DOOR_TOP_Z_M + 0.07), "trim", collide=False)
    room.knob_y("Trim/ClosetKnob", (cx1 - 0.07, door_face_y, 0.92), 0.028, 0.065, "brass")

    # Hallway doorway casing.
    hx0, hx1 = HALLWAY_DOOR_X_M
    room.box("Trim/HallCasing_Left", (hx0 - 0.07, 0.0, 0.0), (hx0, 0.02, DOOR_TOP_Z_M + 0.07), "trim", collide=False)
    room.box("Trim/HallCasing_Right", (hx1, 0.0, 0.0), (hx1 + 0.07, 0.02, DOOR_TOP_Z_M + 0.07), "trim", collide=False)
    room.box("Trim/HallCasing_Top", (hx0, 0.0, DOOR_TOP_Z_M), (hx1, 0.02, DOOR_TOP_Z_M + 0.07), "trim", collide=False)

    add_north_window(room)
    add_east_window(room)

    # Flush-mount ceiling light at the room center.
    room.cylinder_z("Trim/CeilingLight", (x / 2, y / 2), (CEILING_Z_M - 0.10, CEILING_Z_M), 0.19, "trim")


def add_north_window(room: RoomWriter) -> None:
    """Add the north window's frame, glass, sill, curtain rod and two curtains."""
    y = ROOM_Y_M
    t = WALL_THICKNESS_M
    x0, x1 = NORTH_WINDOW_X_M
    z0, z1 = NORTH_WINDOW_Z_M
    f = 0.05
    room.box("Trim/NorthWindow_Glass", (x0, y + t / 2 - 0.005, z0), (x1, y + t / 2 + 0.005, z1), "glass")
    room.box("Trim/NorthWindow_FrameLeft", (x0 - f, y - 0.02, z0), (x0, y + t, z1), "trim", collide=False)
    room.box("Trim/NorthWindow_FrameRight", (x1, y - 0.02, z0), (x1 + f, y + t, z1), "trim", collide=False)
    room.box("Trim/NorthWindow_FrameTop", (x0 - f, y - 0.02, z1), (x1 + f, y + t, z1 + f), "trim", collide=False)
    room.box("Trim/NorthWindow_Sill", (x0 - 0.08, y - 0.06, z0 - 0.03), (x1 + 0.08, y + t, z0), "trim", collide=False)
    add_sash_grid(room, "NorthWindow", (x0, x1), (z0, z1), y + t / 2, "y")
    rod_z = z1 + 0.15
    room.box(
        "Trim/NorthWindow_Rod",
        (x0 - 0.35, y - 0.12, rod_z - 0.012),
        (x1 + 0.35, y - 0.10, rod_z + 0.012),
        "dresser",
        collide=False,
    )
    room.box(
        "Trim/NorthWindow_CurtainLeft",
        (x0 - 0.33, y - 0.14, 0.75),
        (x0 - 0.05, y - 0.06, rod_z),
        "curtain",
        collide=False,
    )
    room.box(
        "Trim/NorthWindow_CurtainRight",
        (x1 + 0.05, y - 0.14, 0.75),
        (x1 + 0.33, y - 0.06, rod_z),
        "curtain",
        collide=False,
    )


def add_east_window(room: RoomWriter) -> None:
    """Add the east window's frame, glass, sill, curtain rod and two tied-back curtains."""
    x = ROOM_X_M
    t = WALL_THICKNESS_M
    y0, y1 = EAST_WINDOW_Y_M
    z0, z1 = EAST_WINDOW_Z_M
    f = 0.05
    room.box("Trim/EastWindow_Glass", (x + t / 2 - 0.005, y0, z0), (x + t / 2 + 0.005, y1, z1), "glass")
    room.box("Trim/EastWindow_FrameSouth", (x - 0.02, y0 - f, z0), (x + t, y0, z1), "trim", collide=False)
    room.box("Trim/EastWindow_FrameNorth", (x - 0.02, y1, z0), (x + t, y1 + f, z1), "trim", collide=False)
    room.box("Trim/EastWindow_FrameTop", (x - 0.02, y0 - f, z1), (x + t, y1 + f, z1 + f), "trim", collide=False)
    room.box("Trim/EastWindow_Sill", (x - 0.05, y0 - 0.08, z0 - 0.03), (x + t, y1 + 0.08, z0), "trim", collide=False)
    add_sash_grid(room, "EastWindow", (y0, y1), (z0, z1), x + t / 2, "x")
    # Pulled-down cellular shade over the upper two thirds of the window.
    room.box("Trim/EastWindow_Shade", (x - 0.03, y0, z0 + 0.25), (x - 0.02, y1, z1), "trim", collide=False)
    rod_z = z1 + 0.12
    room.box(
        "Trim/EastWindow_Rod",
        (x - 0.12, y0 - 0.25, rod_z - 0.012),
        (x - 0.10, y1 + 0.25, rod_z + 0.012),
        "dresser",
        collide=False,
    )
    # Curtains are tied back and end near the window sill, above the table.
    room.box(
        "Trim/EastWindow_CurtainSouth",
        (x - 0.14, y0 - 0.12, z0 + 0.10),
        (x - 0.06, y0 + 0.06, rod_z),
        "curtain",
        collide=False,
    )
    room.box(
        "Trim/EastWindow_CurtainNorth",
        (x - 0.14, y1 - 0.06, z0 + 0.10),
        (x - 0.06, y1 + 0.12, rod_z),
        "curtain",
        collide=False,
    )


def add_sash_grid(
    room: RoomWriter,
    prefix: str,
    span_R: tuple[float, float],
    z_range_R: tuple[float, float],
    glass_plane_R: float,
    wall_normal_axis: str,
) -> None:
    """Add a double-hung window's six-over-six grid on the room side of its glass (visual only).

    The grid is a meeting rail between the sashes, two vertical muntins and one horizontal muntin per sash.

    Args:
        room: Writer to add the bars with.
        prefix: Name prefix of the bars under ``Trim``.
        span_R: Horizontal extent of the glass along the wall, in the room frame.
        z_range_R: Vertical extent of the glass, in the room frame.
        glass_plane_R: Coordinate of the glass along the wall normal, in the room frame.
        wall_normal_axis: ``"x"`` for a wall facing along x (east), ``"y"`` for one facing along y (north).
    """
    assert wall_normal_axis in ("x", "y"), f"Unknown wall normal axis '{wall_normal_axis}'"
    s0, s1 = span_R
    z0, z1 = z_range_R
    z_mid = (z0 + z1) / 2
    muntin, rail = 0.018, 0.04
    # Each bar: (span range, z range, depth from the glass toward the room).
    bars = {"MeetingRail": ((s0, s1), (z_mid - rail / 2, z_mid + rail / 2), 0.03)}
    for i in (1, 2):
        s = s0 + (s1 - s0) * i / 3
        bars[f"Muntin_Vertical{i}"] = ((s - muntin / 2, s + muntin / 2), (z0, z1), 0.018)
    for sash, z in {"Lower": (z0 + z_mid) / 2, "Upper": (z_mid + z1) / 2}.items():
        bars[f"Muntin_{sash}"] = ((s0, s1), (z - muntin / 2, z + muntin / 2), 0.016)
    for name, ((u0, u1), (b0, b1), depth) in bars.items():
        d0, d1 = glass_plane_R - depth, glass_plane_R - 0.005
        if wall_normal_axis == "y":
            min_xyz_R, max_xyz_R = (u0, d0, b0), (u1, d1, b1)
        else:
            min_xyz_R, max_xyz_R = (d0, u0, b0), (d1, u1, b1)
        room.box(f"Trim/{prefix}_{name}", min_xyz_R, max_xyz_R, "trim", collide=False)


def add_table(room: RoomWriter) -> None:
    """Add the white Parsons table: a square top over a deep apron, with square legs flush with its edges."""
    cx, cy = TABLE_CENTER_XY_R
    sx, sy = TABLE_SIZE_XY_M
    x0, x1 = cx - sx / 2, cx + sx / 2
    y0, y1 = cy - sy / 2, cy + sy / 2
    top_z0 = TABLE_HEIGHT_M - TABLE_TOP_THICKNESS_M
    leg = 0.05
    room.xform("Table")
    room.box("Table/Top", (x0, y0, top_z0), (x1, y1, TABLE_HEIGHT_M), "table")
    # The apron and legs are flush with the top's edges, so the edge reads as one deep band, as on the real table.
    apron_z0 = top_z0 - 0.08
    apron_t = 0.02
    room.box("Table/Apron_South", (x0 + leg, y0, apron_z0), (x1 - leg, y0 + apron_t, top_z0), "table")
    room.box("Table/Apron_North", (x0 + leg, y1 - apron_t, apron_z0), (x1 - leg, y1, top_z0), "table")
    room.box("Table/Apron_West", (x0, y0 + leg, apron_z0), (x0 + apron_t, y1 - leg, top_z0), "table")
    room.box("Table/Apron_East", (x1 - apron_t, y0 + leg, apron_z0), (x1, y1 - leg, top_z0), "table")
    for name, (lx, ly) in {
        "SouthWest": (x0, y0),
        "SouthEast": (x1 - leg, y0),
        "NorthWest": (x0, y1 - leg),
        "NorthEast": (x1 - leg, y1 - leg),
    }.items():
        room.box(f"Table/Leg_{name}", (lx, ly, 0.0), (lx + leg, ly + leg, top_z0), "table")


def add_dresser(room: RoomWriter) -> None:
    """Add the dresser: body, overhanging top, turned front columns, five drawers with knobs, and feet."""
    top_sx, top_sy = DRESSER_TOP_SIZE_XY_M
    cx = DRESSER_CENTER_X_R
    back_y = 0.01
    top_x0, top_x1 = cx - top_sx / 2, cx + top_sx / 2
    front_y = back_y + top_sy
    top_z0 = DRESSER_HEIGHT_M - 0.03
    foot_h = 0.07
    body_x0, body_x1 = top_x0 + 0.03, top_x1 - 0.03
    body_front_y = front_y - 0.04

    room.xform("Dresser")
    room.box("Dresser/Top", (top_x0, back_y, top_z0), (top_x1, front_y, DRESSER_HEIGHT_M), "dresser_top")
    room.box("Dresser/Body", (body_x0, back_y, foot_h + 0.04), (body_x1, body_front_y, top_z0), "dresser")
    room.box("Dresser/Plinth", (body_x0, back_y, foot_h), (body_x1, body_front_y + 0.015, foot_h + 0.06), "dresser")

    # Turned columns on the front corners, from the plinth to under the top.
    column_r = 0.04
    for name, col_x in {"West": body_x0 + column_r, "East": body_x1 - column_r}.items():
        room.cylinder_z(
            f"Dresser/Column_{name}", (col_x, body_front_y - 0.01), (foot_h, top_z0), column_r, "dresser", collide=True
        )
        room.cylinder_z(
            f"Dresser/Foot_{name}Front", (col_x, body_front_y - 0.01), (0.0, foot_h), 0.03, "dresser", collide=True
        )
        room.cylinder_z(
            f"Dresser/Foot_{name}Back", (col_x, back_y + 0.05), (0.0, foot_h), 0.03, "dresser", collide=True
        )

    # Drawer fronts between the columns: two short drawers on top (with a small center box), then three wide drawers.
    dx0, dx1 = body_x0 + 2 * column_r + 0.01, body_x1 - 2 * column_r - 0.01
    face_y0, face_y1 = body_front_y, body_front_y + 0.02
    gap = 0.012
    wide_drawer_h = 0.19
    z = foot_h + 0.065
    knob_r, knob_projection = 0.016, 0.028
    for i in range(3):
        room.box(f"Dresser/Drawer_Wide{i}", (dx0, face_y0, z), (dx1, face_y1, z + wide_drawer_h), "dresser")
        for side, kx in {"West": dx0 + 0.15, "East": dx1 - 0.15}.items():
            room.knob_y(
                f"Dresser/Knob_Wide{i}_{side}", (kx, face_y1, z + wide_drawer_h / 2), knob_r, knob_projection, "knob"
            )
        z += wide_drawer_h + gap
    top_drawer_h = top_z0 - 0.02 - z
    center_w = 0.12
    mid = (dx0 + dx1) / 2
    room.box(
        "Dresser/Drawer_TopWest",
        (dx0, face_y0, z),
        (mid - center_w / 2 - gap / 2, face_y1, z + top_drawer_h),
        "dresser",
    )
    room.box(
        "Dresser/Drawer_TopCenter",
        (mid - center_w / 2, face_y0, z),
        (mid + center_w / 2, face_y1 + 0.01, z + top_drawer_h),
        "dresser",
    )
    room.box(
        "Dresser/Drawer_TopEast",
        (mid + center_w / 2 + gap / 2, face_y0, z),
        (dx1, face_y1, z + top_drawer_h),
        "dresser",
    )
    # Each short top drawer has two knobs, a fifth of its width in from either end.
    knob_z = z + top_drawer_h / 2
    top_drawers_x = {"West": (dx0, mid - center_w / 2), "East": (mid + center_w / 2, dx1)}
    for name, (sx0, sx1) in top_drawers_x.items():
        for side, fraction in {"West": 0.2, "East": 0.8}.items():
            kx = sx0 + fraction * (sx1 - sx0)
            room.knob_y(f"Dresser/Knob_Top{name}_{side}", (kx, face_y1, knob_z), knob_r, knob_projection, "knob")
    # The center panel carries a flat turned rosette, not a knob: a disc with a low boss in its middle.
    panel_face_y = face_y1 + 0.01
    room.cylinder_y("Dresser/Rosette_Disc", (mid, panel_face_y + 0.004, knob_z), 0.008, 0.032, "knob")
    room.cylinder_y("Dresser/Rosette_Boss", (mid, panel_face_y + 0.011, knob_z), 0.006, 0.014, "knob")


def write_room_usd(output_path: pathlib.Path) -> None:
    """Write the room scene to ``output_path`` with ``/MeasuredRoom`` as its default prim."""
    stage = Usd.Stage.CreateNew(str(output_path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/MeasuredRoom")
    stage.SetDefaultPrim(root.GetPrim())

    room = RoomWriter(stage, "/MeasuredRoom")
    add_shell(room)
    add_trim_and_fixtures(room)
    add_table(room)
    add_dresser(room)
    stage.GetRootLayer().Save()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent / "measured_room.usda",
        help="Path of the USD file to write.",
    )
    args = parser.parse_args()
    if args.output.exists():
        args.output.unlink()
    write_room_usd(args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
