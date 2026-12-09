"""Where EHSBench finds its assets and keeps what it builds.

``EHSBENCH_CACHE`` moves the cache (generated USDs, the downloaded font and person); it defaults to ``.cache`` at the
repository root.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ASSETS = REPO / "assets"
CACHE = Path(os.environ.get("EHSBENCH_CACHE", REPO / ".cache"))
