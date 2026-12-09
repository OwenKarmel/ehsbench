import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

REPO = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(REPO))
# The AutoBio checkout's autobio/ directory, for the tests against the MuJoCo reference follower.
AUTOBIO = Path(os.environ["AUTOBIO"]).expanduser() if os.environ.get("AUTOBIO") else None
# Isaac Lab Arena's Python (e.g. <IsaacLab-Arena>/.venv/bin/python) to test the Arena follower. Pin the GPU first.
ARENA_PYTHON = os.environ.get("ARENA_PYTHON") or None
