"""The EHSBench catalog of Arena environment YAMLs (arena/tasks/), and evaluating a policy on it with Arena's
policy_runner.

    python -m ehsbench.arena.catalog                                  # the tasks, and the command that runs each
    python -m ehsbench.arena.catalog --run --tasks lift_tube open_tube --seeds 0 1 2 --out logs/arena_eval
    python -m ehsbench.arena.catalog --run --policy zero_action --seeds 0   # smoke test

``--run`` runs one policy_runner process per task and seed (a fresh Isaac Sim each, as Harbor trials do; run it from
the Arena runtime's Python, e.g. tools/arena.sh), and writes ``<out>/results.jsonl``: one line per episode with
Arena's ``success``, the layout seed and the run's report. ``--policy`` is any Arena ``--policy_type`` (a registered
name or a dotted class path); it gets the environment's observations and returns the 14 joint targets.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from ..tasks import TASKS

from .episode import task_yaml


def arena_root() -> Path:
    """Arena's checkout: ``$ARENA_ROOT``, else the installed ``isaaclab_arena`` package's parent."""
    if os.environ.get("ARENA_ROOT"):
        return Path(os.environ["ARENA_ROOT"])
    import isaaclab_arena

    return Path(isaaclab_arena.__file__).resolve().parent.parent


def policy_runner_command(task: str, seed: int, *, policy: str = "zero_action", episodes: int = 1,
                          cameras: bool = False, video: bool = False, output: str = "outputs",
                          root: Path | None = None, python: str = sys.executable, extra: list[str] = ()) -> list[str]:
    """The policy_runner command that runs ``episodes`` episodes of ``task`` (its YAML, ``--env_spec``) from layout
    seed ``seed``."""
    runner = (root / "isaaclab_arena/evaluation/policy_runner.py") if root else Path("isaaclab_arena/evaluation/policy_runner.py")
    command = [python, str(runner), "--device", "cuda:0", "--num_envs", "1", "--num_episodes", str(episodes),
               "--seed", str(seed), "--policy_type", policy, "--output_base_dir", output,
               *extra]
    if cameras or video:
        command.append("--enable_cameras")
    if video:
        command.append("--record_camera_video")
    return command + ["--env_spec", str(task_yaml(task))]


def run(tasks: list[str], seeds: list[int], out: Path, *, policy: str, video: bool, timeout_s: float,
        extra: list[str]) -> list[dict]:
    root = arena_root()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in tasks:
        for seed in seeds:
            attempt = out / task / f"seed{seed}"
            attempt.mkdir(parents=True, exist_ok=True)
            command = policy_runner_command(task, seed, policy=policy, video=video, output=str(attempt.resolve()),
                                            root=root, extra=extra)
            started = time.time()
            row = {"task": task, "seed": seed, "policy": policy}
            try:
                with (attempt / "run.log").open("w") as log:
                    subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True,
                                   timeout=timeout_s)
                results = sorted(attempt.glob("*/episode_results_rank0.jsonl"))
                if not results:
                    raise RuntimeError(f"no Arena results file in {attempt}")
                episode = json.loads(results[-1].read_text().splitlines()[0])
                ehs = episode.get("ehsbench", {})
                row.update(success=bool(episode.get("success")), layout_seed=ehs.get("layout_seed"),
                           episode_length=episode.get("episode_length"), sim_s=ehs.get("sim_s"),
                           report=str(results[-1].parent / "index.html"))
            except (subprocess.SubprocessError, OSError, RuntimeError, ValueError) as exc:
                row.update(success=False, error=f"{type(exc).__name__}: {exc}"[:500], log=str(attempt / "run.log"))
            row["wall_s"] = round(time.time() - started, 1)
            rows.append(row)
            with (out / "results.jsonl").open("a") as log:
                log.write(json.dumps(row) + "\n")
            print(f"{task} seed={seed} {'PASS' if row['success'] else row.get('error', 'FAIL')} ({row['wall_s']} s)",
                  flush=True)
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", action="store_true", help="run policy_runner on every task and seed")
    parser.add_argument("--tasks", nargs="+", choices=sorted(TASKS), default=sorted(TASKS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--policy", default="zero_action", help="an Arena --policy_type")
    parser.add_argument("--video", action="store_true", help="record the four cameras (renders every step)")
    parser.add_argument("--timeout-s", type=float, default=1800.0)
    parser.add_argument("--out", type=Path, default=Path("logs/arena_eval"))
    args, extra = parser.parse_known_args(argv)
    if not args.run:
        for task in args.tasks:
            spec = TASKS[task]
            print(f"{task:18s} {spec.episode_length_s:5.0f} s  {spec.instruction}")
            print(f"    --env_spec {task_yaml(task)}")
        return 0
    rows = run(args.tasks, args.seeds, args.out, policy=args.policy, video=args.video, timeout_s=args.timeout_s,
               extra=extra)
    wins = sum(r["success"] for r in rows)
    print(f"{wins}/{len(rows)} episodes succeeded; results in {args.out / 'results.jsonl'}")
    return 0 if all("error" not in r for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
