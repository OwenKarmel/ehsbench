"""Record the torque and reset check at every physics fetch for comparison with stock."""

import argparse
from pathlib import Path
import traceback

import numpy as np

from ehsbench.arena.benchmark import physics_trace
from ehsbench.arena.env import EHSBenchEnv
from ehsbench.tasks import TASKS
from tools.realtime.check_tight_cap import check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=[t.id for t in TASKS.values() if t.seal_torque_nm])
    parser.add_argument("--save", type=Path, required=True)
    args = parser.parse_args()
    if args.save.exists():
        parser.error("Choose a new archive path")
    env = EHSBenchEnv(args.task, cameras=False)
    status = 1
    try:
        with physics_trace(env, True, forces=True) as samples:
            check(env)
        lengths = {len(x) for x in samples.values()}
        if len(lengths) != 1 or 0 in lengths or not all(np.isfinite(x).all() for x in samples.values()):
            raise RuntimeError("Incomplete or non-finite tight cap trace")
        with args.save.open("xb") as output:
            np.savez(output, task=args.task, **samples)
        print(f"Checked {args.task} over {lengths.pop()} physics steps", flush=True)
        if env.realtime:
            print(env.realtime.counts(), flush=True)
        status = 0
    except BaseException:
        traceback.print_exc()
    finally:
        env.close(exit_code=status)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
