"""ehsbench's Isaac Lab Arena plugin (the ``isaaclab_arena.plugins`` entry point in pyproject.toml).

Arena imports this module the first time it looks up a registered component, which registers EHSBench's embodiment
(``ehsbench_bimanual_b601rs``), its scene assets (``ehsbench_measured_room``, ``ehsbench_vessel``, ...) and its task
kind (``EHSBenchTask``), so that the environment YAMLs in arena/tasks/ can name them. Importing it does not start
Isaac Sim or build any asset.
"""

from . import embodiment, scene_assets, task  # noqa: F401  (registration side effects)
