"""Validate the bottle cap's thread under PhysX (Isaac Lab), with no robot: the cap is driven by an external torque.

Run with Isaac Lab's Python, after tools/build_bottle_usd.py, on a GPU you have checked is free:

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 <isaac python> tools/check_cap_thread_isaac.py

The bottle is kinematic (held still); the cap starts seated. While it is twisted, the cap is given the rotational
inertia of a hand or gripper holding it (HAND_INERTIA): a bare 8 g cap (1e-6 kg m^2) cannot be torque-controlled
at 120 Hz. The hand is a PD on the cap's angle tracking a rate-limited target with capped torque, as the
B601's position-controlled wrist would turn it. Phases, each with a pass/fail line:

  1. settle     2 s of gravity only: the cap stays seated (moves < 0.5 mm, turns < 2 degrees)
  2. press      a 5 N straight push down for 0.5 s: the lip holds it (sinks < 0.3 mm)
  2. pull       a 2 N straight pull for 1 s: the thread holds it (rises < 1 mm)
  3. snug       the hand turns the cap clockwise until it stops on the lip and holds it there at SNUG_TORQUE,
                then lets go: the cap stays seated (sinks < 1 mm into the lip, tilts < 3 degrees)
  4. breakaway  anticlockwise torque ramped at 0.1 N m/s until the cap turns 5 degrees: reported, must be
                below the arm's wrist torque (joint6, 7 N m) and above zero
  5. unscrew    the hand turns it anticlockwise at --spin rad/s to 1.6 turns: the cap rises one pitch per turn while engaged (least
                squares slope within 15 % of the pitch) and stays upright (tilt < 5 degrees)
  6. lift       a 0.3 N net upward pull: the cap comes off the neck (rises > 20 mm)
Prints a JSON summary on the last line.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

from isaaclab.app import add_launcher_args, launch_simulation

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import bottle_threads as threads  # noqa: E402

HAND_INERTIA = (5e-4, 5e-4, 5e-4)   # kg m^2, while the cap is twisted
SNUG_TORQUE = 0.3                    # N m, clockwise, a light hand-snug (--snug)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--max-torque", type=float, default=0.5, help="N m, the most the twist may apply")
parser.add_argument("--spin", type=float, default=1.5, help="rad/s, the unscrewing speed target")
parser.add_argument("--log-snug", action="store_true", help="print the snug phase step by step")
parser.add_argument("--snug", type=float, help="N m clockwise in the snug phase (default SNUG_TORQUE)")
add_launcher_args(parser)
args = parser.parse_args()


def main():
    import torch

    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from isaaclab.sim import SimulationContext
    from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg
    import isaaclab.utils.math as math_utils
    from isaaclab_physx.physics import PhysxCfg

    sim_cfg = sim_utils.SimulationCfg(
        device=args.device, dt=1 / 120, gravity=(0.0, 0.0, -9.81),
        physics=PhysxCfg(solver_type=1, max_position_iteration_count=192, max_velocity_iteration_count=1,
                         bounce_threshold_velocity=0.2, friction_offset_threshold=0.01,
                         friction_correlation_distance=0.00625, gpu_max_rigid_contact_count=2**23,
                         gpu_max_rigid_patch_count=2**23, gpu_collision_stack_size=2**28, gpu_max_num_partitions=1),
        physics_material=RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
    )
    usd = REPO / "assets" / "tasks" / "b601_bottle" / "usd"
    with launch_simulation(sim_cfg, args):
        sim = SimulationContext(sim_cfg)
        cfg = sim_utils.GroundPlaneCfg()
        cfg.func("/World/ground", cfg)
        light = sim_utils.DomeLightCfg(intensity=2000.0)
        light.func("/World/light", light)
        bottle = RigidObject(RigidObjectCfg(
            prim_path="/World/bottle",
            spawn=sim_utils.UsdFileCfg(usd_path=str(usd / "bottle.usda"),
                                       rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
        ))
        cap = RigidObject(RigidObjectCfg(
            prim_path="/World/cap",
            spawn=sim_utils.UsdFileCfg(usd_path=str(usd / "cap.usda")),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, threads.SEATED_Z)),
        ))
        sim.reset()
        dt = sim.get_physics_dt()
        threads_cap_weight = 0.008 * 9.81
        x_axis = torch.tensor([[1.0, 0.0, 0.0]], device=sim.device)
        state = {"turn": 0.0, "last_yaw": None}

        def read():
            q = cap.data.root_quat_w.torch
            x = math_utils.quat_apply(q, x_axis)[0]
            yaw = math.atan2(float(x[1]), float(x[0]))
            if state["last_yaw"] is not None:
                d = (yaw - state["last_yaw"] + math.pi) % (2 * math.pi) - math.pi
                state["turn"] += d / (2 * math.pi)
            state["last_yaw"] = yaw
            pos = cap.data.root_pos_w.torch[0]
            up = math_utils.quat_apply(q, torch.tensor([[0.0, 0.0, 1.0]], device=sim.device))[0]
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(up[2])))))
            wz = float(cap.data.root_ang_vel_w.torch[0, 2])
            return float(pos[2]) - threads.SEATED_Z, state["turn"], tilt, wz, float(torch.linalg.norm(pos[:2]))

        def step(force_z=0.0, torque_z=0.0):
            f = torch.tensor([[[0.0, 0.0, force_z]]], device=sim.device)
            t = torch.tensor([[[0.0, 0.0, torque_z]]], device=sim.device)
            cap.permanent_wrench_composer.set_forces_and_torques_index(forces=f, torques=t, is_global=True)
            cap.write_data_to_sim()
            bottle.write_data_to_sim()
            sim.step()
            cap.update(dt)
            bottle.update(dt)
            return read()

        def run(seconds, **kw):
            out = None
            for _ in range(int(round(seconds / dt))):
                out = step(**kw)
            return out

        results = {}
        read()
        rise, turn, tilt, _, off = run(2.0)
        results["settle"] = dict(rise_mm=rise * 1e3, turns=turn, tilt_deg=tilt, off_axis_mm=off * 1e3,
                                 ok=abs(rise) < 5e-4 and abs(turn) * 360 < 2)
        rise, turn, tilt, _, _ = run(0.5, force_z=-5.0)
        results["press"] = dict(rise_mm=rise * 1e3, turned_deg=turn * 360, ok=rise > -3e-4)
        run(0.5)
        rise, turn, tilt, _, _ = run(1.0, force_z=2.0)
        results["pull"] = dict(rise_mm=rise * 1e3, ok=rise < 1e-3)
        run(0.5)

        ixx, iyy, izz = HAND_INERTIA
        cap.set_inertias_index(inertias=torch.tensor([[[ixx, 0, 0, 0, iyy, 0, 0, 0, izz]]], device=sim.device))
        # The hand: a PD on the cap's angle tracking a rate-limited target, its torque capped, like the B601's
        # position-controlled wrist (joint6) gripping the cap. Gains keep kd dt / I and kp dt^2 / I well below 1.
        kp, kd = 0.3 * izz / dt**2, 0.3 * izz / dt

        def twist(rate, tau_max, until_turns=None, seconds=None, log=None):
            target = 2 * math.pi * state["turn"]
            n = 0
            while True:
                if until_turns is not None and abs(state["turn"] - start[0]) >= until_turns:
                    break
                if seconds is not None and n * dt >= seconds or n * dt > 40:
                    break
                angle = 2 * math.pi * state["turn"]
                target += rate * dt
                target = angle + max(-0.35, min(0.35, target - angle))   # no wind-up while the cap is held back
                wz = float(cap.data.root_ang_vel_w.torch[0, 2])
                torque = max(-tau_max, min(tau_max, kp * (target - angle) + kd * (rate - wz)))
                rise, turn, tilt, wz, off = step(torque_z=torque)
                n += 1
                if log is not None and n % 3 == 0:
                    log.append((turn - start[0], rise - start[1], tilt, torque, wz))
            return n * dt

        snug = args.snug if args.snug is not None else SNUG_TORQUE
        start = [state["turn"], read()[0]]
        snug_log = []
        twist(-1.0, snug, seconds=1.0, log=snug_log)   # turn clockwise at 1 rad/s until the cap stops, then hold snug
        if args.log_snug:
            print(f"  snug from rise {start[1] * 1e3:.3f} mm")
            for t, r, tl, q, w in snug_log[::4]:
                print(f"  snug turn {t * 360:7.1f} deg  rise {r * 1e3:6.3f} mm  tilt {tl:5.2f} deg  torque {q:+.3f}  speed {w:+.2f}")
        rise, turn, tilt, _, _ = run(0.5)          # let go
        results["snug"] = dict(torque_Nm=snug, turned_deg=(turn - start[0]) * 360, rise_mm=rise * 1e3,
                               tilt_deg=tilt, ok=rise > -1e-3 and tilt < 3)

        start = [state["turn"], read()[0]]
        torque = 0.0
        while state["turn"] - start[0] < 5 / 360 and torque < args.max_torque:
            torque += 0.1 * dt
            step(torque_z=torque)
        results["breakaway"] = dict(torque_Nm=torque, ok=0 < torque < args.max_torque)
        run(0.3)

        log = []
        start = [state["turn"], read()[0]]
        turn0, rise0 = start
        seconds = twist(args.spin, args.max_torque, until_turns=1.6, log=log)
        steps = int(round(seconds / dt))
        engaged = [(t, r) for t, r, *_ in log if 0.15 < t < 1.0]   # after the ~0.1 turn of backlash
        n = len(engaged)
        st, sr = sum(t for t, _ in engaged), sum(r for _, r in engaged)
        slope = (sum(t * r for t, r in engaged) - st * sr / n) / (sum(t * t for t, _ in engaged) - st * st / n) \
            if n > 3 else float("nan")
        engaged_log = [x for x in log if 0.15 < x[0] < 1.0]
        results["unscrew"] = dict(
            turns=state["turn"] - turn0, seconds=steps * dt, rise_mm=(read()[0] - rise0) * 1e3,
            rise_per_turn_mm=slope * 1e3, pitch_mm=threads.PITCH * 1e3,
            mean_torque_Nm=sum(abs(x[3]) for x in engaged_log) / max(len(engaged_log), 1),
            mean_speed=sum(x[4] for x in engaged_log) / max(len(engaged_log), 1),
            max_tilt_deg=max(x[2] for x in log),
            ok=state["turn"] - turn0 >= 1.6 and abs(slope - threads.PITCH) < 0.15 * threads.PITCH
            and max(x[2] for x in log) < 5)
        for t, r, tl, q, w in log[:: max(len(log) // 16, 1)]:
            print(f"  turn {t:5.2f}  rise {r * 1e3:6.2f} mm  tilt {tl:5.2f} deg  torque {q:+.3f} N m  speed {w:5.2f} rad/s")

        rise_before = read()[0]
        lifted = 0.0
        for _ in range(int(2.0 / dt)):
            lifted = step(force_z=0.3 + threads_cap_weight)[0] - rise_before
            if lifted > 0.02:
                break
        results["lift"] = dict(rise_mm=lifted * 1e3, ok=lifted > 0.02,
                               geometric_release_turns=threads.release_turns())

        for name, r in results.items():
            print(f"{'PASS' if r['ok'] else 'FAIL'} {name}: " + ", ".join(
                f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items() if k != "ok"))
        print(json.dumps(results))


if __name__ == "__main__":
    main()
