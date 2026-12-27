"""Coverage checks for instrumented B601-RS replays. No simulation dependencies."""

from __future__ import annotations

import numpy as np

# The fixed palm has its own PhysX rigid body. The motor coupler has no collider.
CROSS_LINKS = (*(f"link{i}" for i in range(1, 7)), "gripper_end", "gripper_left", "gripper_right")
CONTACT_CASES = ("cross", "fingers", "nested", "forearms", "mixed", "turning", "finger_turn", "three_way")
SEAL_CASES = ("breakaway", "jam", "braked_three_way")



# Column order follows ehsContactStatsV2, V3 and V4. The mesh pair
# counts launches, while all other columns are substep flags.
_INSPECTIONS = ("cross_candidates", "cross_fused", "drive_candidates", "drive_fused",
                "compliant_candidates", "compliant_fused", "wide_candidates", "wide_fused",
                "large_mesh_queries", "large_mesh_accelerated")


def inspection_totals(checks, steps):
    """Validate the columns before computing totals or combining substep flags."""
    checks = np.asarray(checks)
    if (steps <= 0 or checks.shape not in ((steps, 6), (steps, 8), (steps, 10))
            or checks.dtype.kind not in "iu" or not np.isin(checks[:, :8], (0, 1)).all()
            or np.any(checks < 0) or np.any(checks[:, 1::2] > checks[:, ::2])):
        raise ValueError("Expected one valid solver inspection per substep")
    totals = {k: int(col.sum()) for k, col in zip(_INSPECTIONS, checks.T)}
    both = checks[:, 1] & checks[:, 3]
    totals["drive_and_cross_fused"] = int(both.sum())
    if checks.shape[1] >= 8:
        totals["wide_drive_and_cross_fused"] = int((both & checks[:, 7]).sum())
    return totals


def payload_hash(trace):
    """Hash the simulation arrays, independent of compression and archive order."""
    import hashlib

    digest = hashlib.sha256()
    for name in sorted(trace):
        value = np.asarray(trace[name])
        digest.update(repr((name, value.dtype.str, value.shape)).encode("utf-8") + b"\0")
        digest.update(value.tobytes())
    return digest.hexdigest()


def save_inspections(path, checks, trace):
    """Keep solver decisions separate from the fields shared with plain Isaac Sim."""
    checks = np.asarray(checks)
    inspection_totals(checks, len(trace["physics.cap.transform"]))
    np.savez_compressed(path, payload_sha256=payload_hash(trace),
                        columns=_INSPECTIONS[:checks.shape[1]], checks=checks)


def read_inspections(path, steps, payload_sha256):
    with np.load(path, allow_pickle=False) as data:
        if data["payload_sha256"].item() != payload_sha256:
            raise ValueError("Solver statistics belong to a different replay")
        checks = data["checks"]
        totals = inspection_totals(checks, steps)
        if not np.array_equal(data["columns"], _INSPECTIONS[:checks.shape[1]]):
            raise ValueError("Unexpected order of solver counters")
    return checks, totals


def relative_motion(vessel, cap):
    """Return unwrapped relative yaw and cap offset along the moving vessel axis."""
    from scipy.spatial.transform import Rotation

    vessel = np.asarray(vessel, dtype=np.float64).reshape(-1, 7)
    cap = np.asarray(cap, dtype=np.float64).reshape(-1, 7)
    if vessel.shape != cap.shape or not len(cap) or not np.isfinite([vessel, cap]).all():
        raise ValueError("Expected matching, finite rigid body trajectories")
    inverse = Rotation.from_quat(vessel[:, 3:]).inv()
    relative = (inverse * Rotation.from_quat(cap[:, 3:])).as_quat()
    angle = np.unwrap(2 * np.arctan2(relative[:, 2], relative[:, 3]))
    height = inverse.apply(cap[:, :3] - vessel[:, :3])[:, 2]
    return angle, height


def _continuous_turns(direct, loads, turning, change, limit):
    """Longest forward runs with a fixed finger pair, cap holder and, if required, shared jaw."""
    sides, fingers = ("left", "right"), ("fixed", "moving")
    runs = dict(finger=None, three_way=None)
    if limit is not None:
        runs["braked_three_way"] = None

    if not turning.any() or not np.any(direct[turning] > .5):
        return runs

    def record(kind, mask, force, left, right, cap_side, shared=None):
        if not mask.any():
            return
        edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
        for start, stop in edges.reshape(-1, 2):
            steps = int(stop - start)
            best = runs[kind]
            if best and (steps, -start) <= (best["steps"], -best["first"]):
                continue
            # Indices include the two endpoint fetches. Each angle change
            # is measured from the immediately preceding physics sample.
            row = dict(first=int(start), last=int(stop - 1), steps=steps,
                       left=fingers[left], right=fingers[right], cap_hand=sides[cap_side],
                       net_rad=float(change[start:stop].sum()), min_force_N=float(force[start:stop].min()))
            if shared is not None:
                row["shared_hand"] = sides[shared]
            if kind == "braked_three_way":
                row["min_limit_Nm"] = float(limit[start:stop].min())
            runs[kind] = row

    for cap_side in range(2):
        # Each jaw of the cap hand must load the cap and each jaw of
        # the other hand the vessel throughout this run.
        grip = np.minimum(loads[cap_side, :, :, 1].min(axis=0), loads[1 - cap_side, :, :, 0].min(axis=0))
        for left, right in np.ndindex(2, 2):
            force = np.minimum(grip, direct[:, left, right])
            mask = turning & (force > .5)
            if not mask.any():
                continue
            record("finger", mask, force, left, right, cap_side)
            for side, jaw in enumerate((left, right)):
                floor = np.minimum(force, loads[side, jaw].min(axis=1))
                shared = mask & (floor > .5)
                record("three_way", shared, floor, left, right, cap_side, side)
                if limit is not None:
                    record("braked_three_way", shared & (limit > 0.), floor, left, right, cap_side, side)
    return runs


def coverage(samples, fused=None, drive_fused=None):
    """Count loaded contacts at the same 240 Hz fetch, never across control ticks."""
    yaw, height = relative_motion(samples["physics.vessel.transform"], samples["physics.cap.transform"])
    n = len(yaw)

    def normal(name, filters):
        values = np.asarray(samples[f"physics.{name}.pair_normal"])
        # Never combine an arm collision from one environment with the
        # jaw load or cap rotation of another.
        if values.shape not in ((n, 1, filters, 3), (n, filters, 3)) or not np.isfinite(values).all():
            raise ValueError(f"Incomplete {name} contact samples")
        return np.linalg.norm(values.reshape(n, filters, 3), axis=-1)

    forces = np.stack([normal("cross_" + name, len(CROSS_LINKS)) for name in CROSS_LINKS], axis=1)
    force = forces.max(axis=(1, 2))
    pairs = []
    for i, j in np.argwhere(forces.max(axis=0) > .5):
        series = forces[:, i, j]
        steps = np.flatnonzero(series > .5)
        pairs.append(dict(left=CROSS_LINKS[i], right=CROSS_LINKS[j], steps=len(steps),
                          first=int(steps[0]), last=int(steps[-1]), peak_step=int(series.argmax()),
                          peak_N=float(series.max())))
    cross = force > 0.5
    # Each hand must contribute two distinct loaded fingers on the
    # same step. Two contacts on just one finger are insufficient.
    left, right = (CROSS_LINKS.index("gripper_" + side) for side in ("left", "right"))
    pads = forces > .5
    dual = ((pads[:, left, right] & pads[:, right, left]) |
            (pads[:, left, left] & pads[:, right, right]))
    # Isolate link-to-link impacts. Exclude simultaneous hand contacts
    # and other cross-arm pairs even if the forearms also carry load.
    single = pads.sum(axis=(1, 2)) == 1
    masks = {name + "_only": single & pads[:, i, i] for i, name in enumerate(CROSS_LINKS) if name in ("link4", "link5")}
    sides, fingers = ("left", "right"), ("fixed", "moving")
    loads = np.array([[normal(f"{side}_contact_{jaw}", 2) for jaw in fingers] for side in sides])
    jaws = loads > 0.5

    def opposed(contacts):
        left, right = contacts
        return (left[:, 0] & right[:, 1]) | (right[:, 0] & left[:, 1])

    grasp = opposed(jaws.any(axis=1))
    change = np.diff(yaw, prepend=yaw[0])
    # Ignore a loose cap spinning after removal. The normal thread releases
    # after 5.5 mm. Measure positive rotation in the vessel frame.
    v = samples["physics.vessel.transform"].reshape(-1, 7)
    c = samples["physics.cap.transform"].reshape(-1, 7)
    delta = c[:, :3].astype(np.float64) - v[:, :3]
    offset2 = np.sum(delta * delta, axis=1) - height * height
    seated = (np.abs(height - height[0]) < 0.0055) & (offset2 < .003 ** 2)
    turning = (change > 0.05 / 240) & seated
    loaded = cross & grasp & seated
    mixed = loaded & turning
    # A hand can keep pushing the cap with only one jaw after it slips.
    # Count a closed pinch only when both jaws on each object are loaded.
    pinch = cross & opposed(jaws.all(axis=1)) & seated
    # Contact between two actual fingers is stricter than touching the
    # opposite wrist or palm. Either hand may be the one turning the cap.
    direct = forces[:, left:right + 1, left:right + 1]
    finger = pinch & (direct > .5).any(axis=(1, 2))
    # The left and right cross-contact axes follow the B601-RS jaw body
    # order (fixed, moving). Only the jaw with all three simultaneous
    # loads qualifies. Count each step once even if two jaws qualify.
    contact = np.stack([direct.max(axis=2).T, direct.max(axis=1).T])
    shared = (contact > .5) & jaws.all(axis=-1) & pinch
    three_way = shared.any(axis=(0, 1))
    shared_jaws = []
    for side, jaw in np.argwhere(shared.any(axis=2)):
        steps = np.flatnonzero(shared[side, jaw])
        vessel, cap = loads[side, jaw, steps].max(axis=0)
        shared_jaws.append(dict(side=sides[side], jaw=fingers[jaw], steps=len(steps),
                                first=int(steps[0]), last=int(steps[-1]),
                                peak_vessel_N=float(vessel), peak_cap_N=float(cap),
                                peak_opposing_jaw_N=float(contact[side, jaw, steps].max())))
    result = dict(cross=int(cross.sum()), peak_cross_N=float(force.max()), pairs=pairs, opposed_grasp=int(grasp.sum()),
                  finger_pairs=int(dual.sum()), mixed=int(mixed.sum()), mixed_rad=float(change[mixed].sum()),
                  loaded_steps=int(loaded.sum()), loaded_net_rad=float(change[loaded].sum()),
                  pinch_steps=int(pinch.sum()), pinch_turning=int((pinch & turning).sum()),
                  pinch_net_rad=float(change[pinch].sum()),
                  finger_pinch=int(finger.sum()), finger_turning=int((finger & turning).sum()),
                  finger_net_rad=float(change[finger].sum()),
                  three_way_steps=int(three_way.sum()), three_way_jaws=shared_jaws,
                  three_way_turning=int((three_way & turning).sum()), three_way_net_rad=float(change[three_way].sum()))
    # Confirm the actual jaw positions on the same fetch as the load.
    # Commands can reverse faster than the motors. Both outer sliders
    # must be at least 8 mm farther open than either inner slider.
    openings = []
    for side in sides:
        key = f"physics.{side}.joints"
        if key in samples:
            q = np.asarray(samples[key])
            if q.shape not in ((n, 1, 9), (n, 9)) or not np.isfinite(q).all():
                raise ValueError(f"Incomplete {side} gripper samples")
            openings.append(q.reshape(n, 9)[:, -2:])
    if len(openings) == 2:
        for side, outer, inner in zip(sides, openings, reversed(openings)):
            masks[side + "_outside"] = dual & (outer.min(axis=1) - inner.max(axis=1) >= .008)
    for name, mask in masks.items():
        result[name] = int(mask.sum())
    if fused is not None:
        hit = np.asarray(fused)
        if hit.shape != (n,) or not np.isin(hit, (0, 1)).all():
            raise ValueError("Expected one cross-arm solver flag per substep")
        hit = hit.astype(bool)
        for name, mask in masks.items():
            result[name + "_fused"] = int((mask & hit).sum())
        result.update(cross_fused=int((hit & cross).sum()), mixed_fused=int((hit & mixed).sum()),
                      finger_pairs_fused=int((hit & dual).sum()), mixed_fused_rad=float(change[hit & mixed].sum()),
                      loaded_fused=int((hit & loaded).sum()), loaded_fused_net_rad=float(change[hit & loaded].sum()),
                      pinch_fused=int((hit & pinch).sum()),
                      pinch_turning_fused=int((hit & pinch & turning).sum()),
                      pinch_fused_net_rad=float(change[hit & pinch].sum()),
                      finger_pinch_fused=int((hit & finger).sum()),
                      finger_turning_fused=int((hit & finger & turning).sum()),
                      finger_fused_net_rad=float(change[hit & finger].sum()),
                      three_way_steps_fused=int((hit & three_way).sum()),
                      three_way_turning_fused=int((hit & three_way & turning).sum()),
                      three_way_fused_net_rad=float(change[hit & three_way].sum()))
    limit = None
    if "physics.seal.limit_Nm" in samples:
        # This is the configured torque ceiling at the start of the
        # substep. Zero disables the drive. It is not a measured torque.
        limit = np.asarray(samples["physics.seal.limit_Nm"])
        if limit.shape != (n,) or not np.isfinite(limit).all() or np.any(limit < 0):
            raise ValueError("Expected one finite, nonnegative seal torque limit per substep")
        braked = pinch & (limit > 0.)
        result.update(braked_pinch=int(braked.sum()), braked_turning=int((braked & turning).sum()),
                      braked_net_rad=float(change[braked].sum()),
                      braked_peak_limit_Nm=float(limit[braked].max(initial=0.)))
        # Filter order is vessel, cap. Require both at the very same jaw
        # and fetch, in addition to the opposing four-jaw grip.
        both = jaws.all(axis=-1) & braked
        jam = both.any(axis=(0, 1))
        jam_jaws = []
        for side, jaw in np.argwhere(both.any(axis=2)):
            steps = np.flatnonzero(both[side, jaw])
            vessel, cap = loads[side, jaw, steps].max(axis=0)
            jam_jaws.append(dict(side=sides[side], jaw=fingers[jaw], steps=len(steps), first=int(steps[0]),
                                 last=int(steps[-1]), peak_vessel_N=float(vessel), peak_cap_N=float(cap)))
        result.update(jam_steps=int(jam.sum()), jam_turning=int((jam & turning).sum()),
                      jam_net_rad=float(change[jam].sum()), jam_jaws=jam_jaws,
                      jam_peak_vessel_N=float(loads[..., 0][both].max(initial=0.)),
                      jam_peak_cap_N=float(loads[..., 1][both].max(initial=0.)))
        # Require the jaw that loads both objects to be the one in
        # contact with the opposite finger while the seal is enabled.
        braked_shared = three_way & braked
        result.update(braked_three_way_steps=int(braked_shared.sum()),
                      braked_three_way_turning=int((braked_shared & turning).sum()),
                      braked_three_way_net_rad=float(change[braked_shared].sum()))
        if drive_fused is not None:
            drive = np.asarray(drive_fused)
            if fused is None or drive.shape != (n,) or not np.isin(drive, (0, 1)).all():
                raise ValueError("Expected one cross-arm and drive solver flag per substep")
            simultaneous = braked & hit & drive.astype(bool)
            result.update(braked_pinch_fused=int(simultaneous.sum()),
                          braked_turning_fused=int((simultaneous & turning).sum()),
                          braked_fused_net_rad=float(change[simultaneous].sum()))
            jammed = jam & simultaneous
            result.update(jam_steps_fused=int(jammed.sum()), jam_turning_fused=int((jammed & turning).sum()),
                          jam_fused_net_rad=float(change[jammed].sum()))
            braked_shared_hit = braked_shared & simultaneous
            result.update(braked_three_way_steps_fused=int(braked_shared_hit.sum()),
                          braked_three_way_turning_fused=int((braked_shared_hit & turning).sum()),
                          braked_three_way_fused_net_rad=float(change[braked_shared_hit].sum()))
    elif drive_fused is not None:
        raise ValueError("Missing seal torque limits")
    result["continuous_turns"] = _continuous_turns(direct, loads, turning, change, limit)
    return result


def covered(result, kind, accelerated):
    suffix = "_fused" if accelerated else ""
    if kind == "cross":
        return result["cross" + suffix] >= 8
    if kind == "fingers":
        return result["finger_pairs" + suffix] >= 8
    if kind == "nested":
        return min(result.get(side + "_outside" + suffix, 0) for side in ("left", "right")) >= 8
    if kind == "forearms":
        return min(result["link4_only" + suffix], result["link5_only" + suffix]) >= 8
    if kind == "mixed":
        return result["mixed" + suffix] >= 4 and result["mixed" + suffix + "_rad"] >= .01
    if kind == "three_way":
        return (covered(result, "finger_turn", accelerated) and result["three_way_turning" + suffix] >= 4
                and result["three_way" + suffix + "_net_rad"] >= .01 and result["three_way_net_rad"] >= .01)
    if kind == "finger_turn":
        return (covered(result, "turning", accelerated) and result["finger_turning" + suffix] >= 4
                and result["finger" + suffix + "_net_rad"] >= .01 and result["finger_net_rad"] >= .01)
    if kind == "turning":
        # Do not hide backward slip by dropping one-jaw or fallback samples.
        return (result["pinch_turning" + suffix] >= 4
                and result["pinch" + suffix + "_net_rad"] >= .01
                and result["loaded" + suffix + "_net_rad"] >= .01
                and result["pinch_net_rad"] >= .01 and result["loaded_net_rad"] >= .01)
    if kind in SEAL_CASES:
        # Check the entire interval as well, so selecting just the fused
        # samples cannot hide backward slip on an ordinary SDK step.
        def advances(label):
            return (result.get(label + "_turning" + suffix, 0) >= 4
                    and result[label + suffix + "_net_rad"] >= .01 and result[label + "_net_rad"] >= .01)

        if kind == "braked_three_way":
            return (advances("braked_three_way") and advances("braked") and advances("jam")
                    and covered(result, "three_way", accelerated))
        return advances("braked") and (kind == "breakaway" or advances("jam"))
    raise ValueError(kind)


def first_payload_difference(expected, actual):
    """First differing row, including changes in the sign of FP zero."""
    if expected.shape != actual.shape or expected.dtype != actual.dtype or expected.dtype.hasobject:
        raise ValueError("Expected matching array shapes and non-object dtypes")
    a, b = (np.ascontiguousarray(x).view(np.uint8) for x in (expected, actual))
    if np.array_equal(a, b):
        return None
    if not expected.ndim:
        return 0
    # A one-dimensional array expands to itemsize bytes per sample.
    return int(np.flatnonzero((a != b).reshape(len(expected), -1).any(axis=1))[0])


def compare_archives(stock, replay):
    """Compare array payloads including signed zeros, independent of ZIP entry order."""
    if set(stock) != set(replay):
        raise ValueError(f"Missing or extra fields: {sorted(set(stock) ^ set(replay))}")
    errors = {}
    for name in sorted(stock):
        expected, actual = stock[name], replay[name]
        if expected.shape != actual.shape or expected.dtype != actual.dtype:
            errors[name] = "shape or dtype differs"
            continue
        if expected.dtype.kind in "fc" and not np.isfinite(expected).all():
            raise ValueError(f"Non-finite reference in {name}")
        first = first_payload_difference(expected, actual)
        if first is not None:
            errors[name] = f"first difference at sample {first}" if expected.ndim else "different value"
    return errors


def main():
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Check archived physics runs for exact parity and loaded contact.")
    parser.add_argument("stock")
    parser.add_argument("replay")
    parser.add_argument("--solver-stats", help="recount accelerated contacts from per-step solver decisions")
    parser.add_argument("--require-contact", choices=CONTACT_CASES + SEAL_CASES)
    args = parser.parse_args()
    with np.load(args.stock, allow_pickle=False) as stock, np.load(args.replay, allow_pickle=False) as replay:
        errors = compare_archives(stock, replay)
        if not any(k.startswith("physics.") for k in stock):
            parser.error("Expected a physics trace")
        report = dict(fields=len(stock), differences=errors)
        checks = drive = None
        if args.solver_stats:
            checks, report["solver"] = read_inspections(
                args.solver_stats, len(replay["physics.cap.transform"]), payload_hash(replay))
            if "physics.seal.limit_Nm" in replay:
                drive = checks[:, 3]
        if args.require_contact or args.solver_stats:
            report["contacts"] = coverage(stock, None if checks is None else checks[:, 1], drive)
            if args.require_contact and not covered(report["contacts"], args.require_contact, checks is not None):
                errors["coverage"] = "Insufficient loaded contacts on the requested solver path"
        print(json.dumps(report, sort_keys=True))
        return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
