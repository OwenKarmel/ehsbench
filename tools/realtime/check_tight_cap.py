"""Exercise both sides of the torque threshold with equal and opposite impulses in Isaac."""
import argparse
import math

import numpy as np
from scipy.spatial.transform import Rotation

from ehsbench import threads
from ehsbench.arena.env import EHSBenchEnv
from ehsbench.tasks import TASKS


def check(env):
    import torch
    import warp as wp
    from pxr import UsdPhysics, UsdShade

    env.reset(0)
    sim = env.env.unwrapped.sim
    pads = [p for p in sim.stage.Traverse() if p.GetName() == "silicone_pad"]
    assert len(pads) == 4
    for pad in pads:
        material, _ = UsdShade.MaterialBindingAPI(pad).ComputeBoundMaterial("physics")
        prim = material.GetPrim()
        api = UsdPhysics.MaterialAPI(prim)
        assert np.allclose([api.GetStaticFrictionAttr().Get(), api.GetDynamicFrictionAttr().Get()], [1.6, 1.2])
        assert prim.GetAttribute("physxMaterial:compliantContactStiffness").Get() > 0

    device = env.env.unwrapped.device
    ids = wp.array([0], dtype=wp.int32, device=device)
    # Start each probe on the thread helix. A single substep avoids accelerating the
    # free cap under an unrealistic sustained motor torque after it breaks loose.
    for angle, limit, torques in [(0, .35, (.30, .37)), (2, .25, (.22, .28)),
                                  (4, .10, (.07, .14)), (8, 0., (.02,)), (0, .35, (.20,))]:
        env.seal.reset()
        poses = env._layout_poses(env.layout)
        for torque in torques:
            for name in ("vessel", "cap"):
                pos, q = poses[name]
                if name == "cap":
                    pos = np.array(pos) + (0, 0, angle / 360 * threads.PITCH)
                    q = (Rotation.from_quat(q) * Rotation.from_euler("z", angle, degrees=True)).as_quat()
                env._write_pose(name, pos, q)
            env.seal.update()
            start = env.seal.angle
            assert abs(env.seal.torque - limit) < .001
            for name, sign in (("vessel", -1), ("cap", 1)):
                load = wp.from_torch(torch.tensor([[0., 0., sign * torque]], device=device))
                env.scene[name].root_view.apply_forces_and_torques_at_position(None, load, None, ids, True)
            sim.step(render=False)
            env.seal.update()
            delta = math.degrees(env.seal.angle - start)
            print(f"{env.spec.id} at {angle} deg, {torque:.2f} Nm applied, {delta:.4f} deg motion")
            assert (abs(delta) < .1 if torque < limit else delta > .2)
    env.reset(0)
    for _ in range(10):
        result = env.step(env.home)
    assert not result.done and abs(env.seal.angle) < math.radians(1)
    assert env.seal.torque > .32


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=[t.id for t in TASKS.values() if t.seal_torque_nm])
    sim_env = EHSBenchEnv(parser.parse_args().task, cameras=False)
    try:
        check(sim_env)
        print("Tight cap checks passed", flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        sim_env.close(exit_code=1)
        raise
    sim_env.close()
