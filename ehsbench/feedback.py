"""CPU-only observations of the existing Isaac drive and contact state."""

import numpy as np

from . import robot


def arm_feedback(state, target, previous, dt, actuators):
    """Use the two latest physics observations, in wire order. No extra device synchronization."""
    position = np.append(state.q, state.gripper)
    velocity = (position - np.append(previous.q, previous.gripper)) / dt
    joints = []
    for i, name in enumerate(robot.JOINTS):
        drive = actuators[name]
        scale = float(drive.effort_limit_sim)
        demand = drive.stiffness * (target[i] - position[i]) - drive.damping * velocity[i]
        joints.append(dict(position=float(position[i]), target=float(target[i]), velocity=float(velocity[i]),
                           effort=float(np.clip(demand, -scale, scale)), scale=scale))
    return {"joints": joints, "contacts": {name: list(map(float, pair)) for name, pair in state.contacts.items()}}
