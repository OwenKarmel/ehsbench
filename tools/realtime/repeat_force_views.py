"""Repeat reads of existing contact views at fixed simulation steps, after recording the usual trace."""
from contextlib import contextmanager
from pathlib import Path
import argparse
import sys

import numpy as np


def all_readers(env, fields):
    """Use the ordinary physics_trace order, including pose and joint data."""
    sources = {}
    for arm, art in env.arms.items():
        view = art.root_view
        sources[f"physics.{arm}.joints"] = view.get_dof_positions
        sources[f"physics.{arm}.speeds"] = view.get_dof_velocities
        sources[f"physics.{arm}.links"] = view.get_link_transforms
        sources[f"physics.{arm}.velocities"] = view.get_link_velocities
    for name in env._objects():
        view = env.scene[name].root_view
        sources[f"physics.{name}.transform"] = view.get_transforms
        sources[f"physics.{name}.velocity"] = view.get_velocities
    sources.update(fields)
    return sources


def observe(benchmark, args):
    regular = benchmark.physics_trace

    @contextmanager
    def trace(env, enabled, *, forces=False, after_step=None):
        import torch
        import warp as wp
        from ehsbench.arena.benchmark import trace_buffer

        if not enabled or not forces or not env.contact_audit:
            raise ValueError("This diagnostic requires full contact recording")
        if bool(args.expect_accelerated) != (env.realtime is not None):
            raise ValueError("Verify the selected backend with --baseline or --expect-accelerated")
        fields = benchmark.force_trace_fields(env)
        # The first sensor filters by opposing arm. The second filters by
        # object. Both monitor the same fixed finger on the left arm.
        keys = [f"physics.{view}.{what}" for view in ("cross_gripper_left", "left_contact_fixed")
                for what in ("normal", "friction", "pair_normal", "pair_friction")]
        readers = all_readers(env, fields) if args.full_frame else {key: fields[key] for key in keys}
        counter = env.env.unwrapped.sim.get_physics_step_count
        start = counter()
        frames, clocks, cache = [], [], {}
        step = 0

        def reread():
            nonlocal step
            if after_step:
                after_step()
            if args.first_sample <= step < args.stop_sample:
                before = counter()
                if before != start + step + 1:
                    raise RuntimeError("Unexpected physics clock before force sampling")
                reads = []
                for _ in range(args.reads):
                    tensors = [trace_buffer(cache, key, read(), wp.to_torch) for key, read in readers.items()]
                    # Copy each group of readings before refreshing the views in place.
                    reads.append(torch.cat(tensors).detach().cpu().numpy())
                after = counter()
                if after != before:
                    raise RuntimeError("Physics advanced between force reads")
                clocks.append((step, before, after))
                frames.append(np.stack(reads))
            step += 1

        with regular(env, enabled, forces=forces, after_step=reread) as records:
            yield records
        if len(frames) != args.stop_sample - args.first_sample:
            raise RuntimeError("The requested sampling window was incomplete")
        data = np.stack(frames)
        arrays = dict(clock=np.asarray(clocks, dtype=np.int64), initial=np.int64(start))
        offset = 0
        for key in readers:
            _, shape, tensor = cache[key]
            end = offset + tensor.numel()
            if key in keys:
                arrays[key] = data[:, :, offset:end].reshape(len(frames), args.reads, *shape)
            offset = end
        if offset != data.shape[-1] or not np.isfinite(data).all():
            raise RuntimeError("Incomplete or nonfinite readings")
        with args.readbacks.open("xb") as f:
            np.savez_compressed(f, **arrays)
        print(f"Read {len(readers)} fields {args.reads} times at each of {len(frames)} fixed physics steps",
              flush=True)

    return trace


def main():
    from ehsbench.arena import benchmark

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
                                     epilog="Include the usual --commands, --audit-contacts and --save options.")
    parser.add_argument("--expect-accelerated", action="store_true",
                        help="Require the accelerated backend. By default, require plain Isaac Sim.")
    parser.add_argument("--full-frame", action="store_true",
                        help="Refresh every physics field in the usual trace order on every read.")
    parser.add_argument("--first-sample", type=int, required=True)
    parser.add_argument("--stop-sample", type=int, required=True)
    parser.add_argument("--reads", type=int, required=True)
    parser.add_argument("--readbacks", type=Path, required=True)
    args, keep = parser.parse_known_args()
    if args.first_sample < 0 or args.stop_sample <= args.first_sample or args.reads < 2:
        parser.error("Specify a nonempty interval and at least two reads")
    if args.readbacks.suffix != ".npz" or args.readbacks.exists():
        parser.error("Specify a new .npz for the repeated readings")
    outputs = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    outputs.add_argument("--save", type=Path, required=True)
    outputs.add_argument("--save-contact-stats", type=Path)
    outputs.add_argument("--save-final-state", type=Path)
    paths, _ = outputs.parse_known_args(keep)
    trace = paths.save if str(paths.save).endswith(".npz") else Path(str(paths.save) + ".npz")
    if any(p and p.resolve() == args.readbacks.resolve()
           for p in (trace, paths.save_contact_stats, paths.save_final_state)):
        parser.error("Use a separate file for the repeated readings")
    original_args = sys.argv[1:]
    original_trace = benchmark.physics_trace
    try:
        sys.argv[1:] = keep
        benchmark.physics_trace = observe(benchmark, args)
        return benchmark.main()
    finally:
        benchmark.physics_trace = original_trace
        sys.argv[1:] = original_args


if __name__ == "__main__":
    raise SystemExit(main())
