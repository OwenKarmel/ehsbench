"""Build the optional PhysX package and EHSBench's robot-specific CPU IK."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.getenv("ISAAC_ACCELERATOR_ROOT", str(ROOT.parent / "isaac-sim-accelerator")))


def main():
    try:
        from isaac_sim_accelerator.build import main as build
    except ModuleNotFoundError as exc:
        if exc.name != "isaac_sim_accelerator":
            raise
        raise SystemExit("Install isaac-sim-accelerator before building the realtime backend") from exc

    out = build(["--out", str(ROOT / ".cache/realtime"), *sys.argv[1:]])
    with tempfile.TemporaryDirectory(dir=out) as temp:
        library = Path(temp) / "libehsik.so"
        subprocess.run(["g++", "-std=c++17", "-O3", "-fPIC", "-shared", "-ffp-contract=off",
                        Path(__file__).with_name("ik.cpp"), "-o", library], check=True)
        library.replace(out / library.name)


if __name__ == "__main__":
    main()
