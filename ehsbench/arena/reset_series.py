"""Replay ordered episodes in one headless scene, resetting between inputs.

Use simulation only. Each command file contains a complete episode or a deliberate
prefix. Record the stock sequence first and compare in the same order.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import traceback

import numpy as np

from .benchmark import physics_trace, replay_settings, run
from .contact_audit import compare_archives, payload_hash
from .env import CONTROL_HZ, SETTLE_S, EHSBenchEnv


def commands(paths):
    """Resolve a common task and validate all command files before starting Kit."""
    if len(paths) < 2:
        raise ValueError("A reset series needs at least two episodes")
    task = None
    episodes = []
    for source in paths:
        with np.load(source, allow_pickle=False) as z:
            if not {"task", "seed", "actions"}.issubset(z.files):
                raise ValueError(f"Missing task, seed or actions in {source}")
            settings = dict(task=z["task"], seed=z["seed"])
            actions = z["actions"]
        task, seed = replay_settings(task, None, settings)
        if (actions.ndim != 2 or actions.shape[1] != 14 or not len(actions)
                or actions.dtype.kind not in "fiu" or not np.isfinite(actions).all()):
            raise ValueError(f"Expected finite 14-joint commands in {source}")
        episodes.append((source, seed, actions))
    return task, episodes


def _successful_end(outcomes, ticks):
    """Only a single terminal success can justify unused commands."""
    return (ticks > 0 and outcomes.shape == (ticks, 3)
            and not outcomes[:-1, 1:].any()
            and np.array_equal(outcomes[-1], [1, 1, 0]))


def _check_reference(directory, stem, episode, task, seed, actions, digest, allow_early_success):
    with np.load(directory / f"{stem}.npz", allow_pickle=False) as z:
        reference = dict(z)
    replay_settings(task, seed, reference)
    executed = reference["actions"]
    ticks = len(executed)
    expected = payload_hash(dict(task=task, seed=seed, actions=actions[:ticks]))
    if ticks > len(actions) or payload_hash(dict(task=task, seed=seed, actions=executed)) != expected:
        raise ValueError(f"Command mismatch in reference episode {episode}")
    early = ticks < len(actions)
    if early and (not allow_early_success or not _successful_end(reference["outcomes"], ticks)):
        raise ValueError(f"Incomplete reference episode {episode}")
    # When the reference ended early, even removing the unused suffix
    # would leave the executed actions unchanged. Always bind that suffix.
    summary = directory / f"{stem}.json"
    if allow_early_success and not summary.is_file():
        raise ValueError(f"Missing full request for reference episode {episode}")
    if summary.is_file():
        meta = json.loads(summary.read_text())
        if allow_early_success or "requested_command_sha256" in meta:
            required = dict(episode=episode, task=task, seed=seed, requested_ticks=len(actions),
                            requested_command_sha256=digest, ticks=ticks, command_sha256=expected,
                            early_success=early)
            if early:
                required.update(done=True, success=True)
            if any(meta.get(k) != v for k, v in required.items()):
                raise ValueError(f"Command or outcome mismatch in reference episode {episode}")
    return reference


def _settle(env, task, seed, number, output, compare):
    """Trace the reset itself, including every fetch before the first command."""
    seal = getattr(env, "seal", None)
    limits = []
    pose_checks = getattr(env.realtime, "seal_pose_checks", 0)
    observe = (lambda: limits.append(seal.torque)) if seal is not None else None
    with physics_trace(env, True, forces=True, after_step=observe) as frames:
        state = env.reset(seed)
    count = int(SETTLE_S * CONTROL_HZ) * 8
    if seal is not None:
        frames["physics.seal.limit_Nm"] = np.asarray(limits, dtype=np.float64)
    if ("physics.cap.transform" not in frames
            or any(len(data) != count or not np.isfinite(data).all() for data in frames.values())):
        raise RuntimeError(f"Expected {count} finite settling frames per field in episode {number}")
    trace = dict(task=np.asarray(task), seed=np.asarray(seed), **frames)
    path = f"settle-{number:02d}.npz"
    np.savez(output / path, **trace)
    info = dict(physics_steps=count, fields=len(trace), payload_sha256=payload_hash(trace))
    if seal is not None and env.realtime is not None and env.realtime.backend == "accelerated":
        info["seal_pose_checks"] = env.realtime.seal_pose_checks - pose_checks
        if info["seal_pose_checks"] != count:
            raise RuntimeError(f"Incomplete settling pose checks in episode {number}")
    if compare is not None:
        with np.load(compare / path, allow_pickle=False) as prior:
            info["differences"] = compare_archives(prior, trace)
    return state, info


def replay(env, task, episodes, output, compare=None, *, allow_early_success=False, trace_settle=False):
    """Require complete commands by default. Compare all executed frames exactly."""
    accelerated = env.realtime is not None and env.realtime.backend == "accelerated"
    failed = False
    for i, (source, seed, actions) in enumerate(episodes, start=1):
        stem = f"episode-{i:02d}"
        digest = payload_hash(dict(task=task, seed=seed, actions=actions))
        reference = None
        if compare is not None:
            reference = _check_reference(compare, stem, i, task, seed, actions, digest, allow_early_success)
        opts = argparse.Namespace(task=task, seed=seed, commands=actions, scripted=False, pace=False,
                                  save=output / f"{stem}.npz", physics_trace=True, trace_forces=True,
                                  save_contact_stats=output / f"{stem}-stats.npz" if accelerated else None)
        if trace_settle:
            state, settling = _settle(env, task, seed, i, output, compare)
            result = run(env, opts, reference, initial_state=state)
            result["settling"] = settling
            failed |= bool(settling.get("differences"))
        else:
            result = run(env, opts, reference)
        executed = actions[:result["ticks"]]
        early = False
        if (allow_early_success and 0 < result["ticks"] < len(actions)
                and result.get("done") and result.get("success")):
            with np.load(opts.save, allow_pickle=False) as trace:
                early = _successful_end(trace["outcomes"], result["ticks"])
        result.update(episode=i, source=source.name, requested_ticks=len(actions),
                      requested_command_sha256=digest, early_success=early,
                      command_sha256=payload_hash(dict(task=task, seed=seed, actions=executed)))
        text = json.dumps(result, sort_keys=True, allow_nan=False)
        (output / f"{stem}.json").write_text(text + "\n")
        print("EHSBench reset", text, flush=True)
        failed |= bool(result.get("differences")) or (result["ticks"] != len(actions) and not early)
        if reference is not None:
            failed |= result["ticks"] != len(reference["actions"])
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="ordered command NPZ files for one task")
    parser.add_argument("--output", required=True, type=Path, help="new directory for episode traces and summaries")
    parser.add_argument("--compare", type=Path, help="directory from a prior --baseline --reset-series run")
    parser.add_argument("--allow-early-success", action="store_true",
                        help="accept a terminal success before the final command, checking the full request "
                             "and the exact terminal tick against the reference")
    parser.add_argument("--trace-settle", action="store_true",
                        help="save and compare the half second of physics before each episode")
    args = parser.parse_args()
    try:
        task, episodes = commands(args.inputs)
        if args.compare is not None:
            files = {p.name for p in args.compare.glob("episode-*.npz") if not p.stem.endswith("-stats")}
            if files != {f"episode-{i:02d}.npz" for i in range(1, len(episodes) + 1)}:
                raise ValueError("The reference directory contains a different number of episodes")
            if args.trace_settle and any(not (args.compare / f"settle-{i:02d}.npz").is_file()
                                         for i in range(1, len(episodes) + 1)):
                raise ValueError("Missing --trace-settle reference files")
        args.output.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    env = EHSBenchEnv(task, cameras=False, contact_audit=True)
    status = 1
    try:
        status = replay(env, task, episodes, args.output, args.compare,
                        allow_early_success=args.allow_early_success, trace_settle=args.trace_settle)
    except BaseException:
        traceback.print_exc()
    finally:
        env.close(exit_code=status)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
