"""The EHSBench scene as registered Isaac Lab Arena assets: the measured room (a background) and the bench's objects.

Environment YAMLs (arena/tasks/*.yaml) name them by registry name, as RoboLab's YAMLs name theirs:

    ehsbench_measured_room   background: the measured room, placed so that its table is under the arms
    ehsbench_vessel          the task's tube or bottle, with its label and liquid (params: task, liquid)
    ehsbench_cap             its cap (params: task)
    ehsbench_tube_rack       a green 5 x 5 tube rack
    ehsbench_tape_square     a taped section of the table
    ehsbench_beaker          the 500 mL beaker
    ehsbench_bench_props     static bench clutter (petri dishes, tape roll)

An object's id in the YAML is its scene name; the task's terms (arena/mdp.py) find the objects by the names
episode.scene_objects gives (vessel, cap, beaker, rack or source_rack and destination_rack, or source_square and
destination_square). Each object starts where the layout of seed 0 puts it; every reset moves it to its episode's
layout. The USDs are generated on first use (arena/assets.py), so construct these only after Isaac Sim has started,
as Arena's runners do; importing this module does not need it.
"""

from __future__ import annotations

from isaaclab_arena.assets.background import Background
from isaaclab_arena.assets.object import Object
from isaaclab_arena.assets.object_type import ObjectType
from isaaclab_arena.assets.register import register_asset
from isaaclab_arena.utils.pose import Pose

from .. import rig
from ..paths import ASSETS
from ..tasks import TASKS, sample_layout

ROOM_USD = ASSETS / "scenes" / "measured_room" / "measured_room.usda"
"""The measured room (assets/scenes/measured_room/)."""

IDENTITY = (0.0, 0.0, 0.0, 1.0)


@register_asset
class MeasuredRoomBackground(Background):
    """The measured room, a static collider, placed so that its table is under the arms (table frame = world)."""

    registry_name = "ehsbench_measured_room"
    tags = ["background"]

    def __init__(self, **kwargs):
        kwargs.setdefault("name", "measured_room")
        super().__init__(usd_path=str(ROOM_USD), object_min_z=-0.3,
                         initial_pose=Pose(position_xyz=tuple(-v for v in rig.T_ORIGIN_R), rotation_xyzw=IDENTITY),
                         **kwargs)


def _seed0_pose(task: str, name: str) -> Pose | None:
    """Where the layout of seed 0 of ``task`` puts the object called ``name``, if anywhere."""
    from .episode import layout_poses

    spec = TASKS[task]
    pose = layout_poses(spec, sample_layout(spec, 0)).get(name)
    return None if pose is None else Pose(position_xyz=pose[0], rotation_xyzw=pose[1])


class _BenchObject(Object):
    """One of the bench's objects, its USD the key ``usd_key`` of assets.scene_usds."""

    registry_name: str
    usd_key: str
    object_type = ObjectType.RIGID
    tags = ["object", "ehsbench"]

    def __init__(self, name: str | None = None, task: str = "lift_tube", liquid: str | None = None, **kwargs):
        from .assets import scene_usds

        name = name or self.usd_key
        assert task in TASKS, f"{self.registry_name}: unknown EHSBench task {task!r}"
        usd = scene_usds(TASKS[task], liquid)[self.usd_key]
        self.task_id, self.liquid = task, liquid or TASKS[task].liquid
        kwargs.setdefault("initial_pose", _seed0_pose(task, name))
        super().__init__(name=name, usd_path=str(usd), object_type=self.object_type, tags=list(self.tags), **kwargs)


@register_asset
class EHSBenchVessel(_BenchObject):
    """The task's vessel (50 mL tube or 200 mL bottle) with its label and liquid; ``liquid`` overrides the task's."""

    registry_name = "ehsbench_vessel"
    usd_key = "vessel"


@register_asset
class EHSBenchCap(_BenchObject):
    registry_name = "ehsbench_cap"
    usd_key = "cap"


@register_asset
class EHSBenchTubeRack(_BenchObject):
    registry_name = "ehsbench_tube_rack"
    usd_key = "rack"


@register_asset
class EHSBenchTapeSquare(_BenchObject):
    registry_name = "ehsbench_tape_square"
    usd_key = "tape_square"


@register_asset
class EHSBenchBeaker(_BenchObject):
    registry_name = "ehsbench_beaker"
    usd_key = "beaker"


@register_asset
class EHSBenchBenchProps(_BenchObject):
    """Static clutter on the bench, beyond where any layout puts a rack, vessel or taped section."""

    registry_name = "ehsbench_bench_props"
    usd_key = "props"
    object_type = ObjectType.BASE

    def __init__(self, name: str | None = None, task: str = "lift_tube", liquid: str | None = None, **kwargs):
        kwargs.setdefault("initial_pose", Pose(position_xyz=(0.0, 0.0, 0.0), rotation_xyzw=IDENTITY))
        super().__init__(name=name or "props", task=task, liquid=liquid, **kwargs)
