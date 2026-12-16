"""Reuse Warp launch commands in the single-environment Lab control loop.

A recorded launch stores kernel arguments, including pointers to device arrays.
It still reads and writes their current data each time. Never record a PhysX
buffer fetch or reuse a sensor reading.
"""

from __future__ import annotations

import warnings


class SensorClock:
    """Advance the unmodified SensorBase timestamp kernel with stable buffers."""

    def __init__(self, sensor, warp, kernel, *, contact=False):
        self.sensor = sensor
        self.original = sensor.update
        self.warp = warp
        self.kernel = kernel
        self.contact = contact
        self.signature = None

    def __call__(self, dt, force_recompute=False):
        s = self.sensor
        if not s._is_initialized:
            return
        buffers = s._is_outdated, s._timestamp, s._timestamp_last_update
        key = s._num_envs, s._device, dt, s.cfg.update_period, tuple((id(b), b.ptr) for b in buffers)
        if self.signature != key:
            try:
                self.launch = self.warp.launch(
                    self.kernel, dim=s._num_envs, inputs=[*buffers, dt, s.cfg.update_period],
                    device=s._device, record_cmd=True,
                )
            except (AttributeError, TypeError, RuntimeError, ValueError) as exc:
                warnings.warn(f"Using Lab's original sensor clock after Warp setup failed: {exc}", stacklevel=2)
                s.update = self.original
                return self.original(dt, force_recompute=force_recompute)
            self.signature = key
            self.buffers = buffers
        s._data_dirty = True
        self.launch.launch()
        if force_recompute:
            s._update_outdated_buffers(force_recompute=force_recompute)
        if self.contact:
            # Match BaseContactSensor.update and PhysX ContactSensor.update.
            # PhysX clears a lost contact on exactly one step. A lazy getter
            # must still see that transient even when nobody reads the data.
            if s.cfg.history_length > 0:
                s._update_outdated_buffers()
            if s._data_dirty:
                s._fetch_physx_buffers(include_pose=False)


class PositionCommands:
    """Cache Lab's indexed position writes for live float targets and Warp selectors."""

    def __init__(self, target, torch, warp, kernel):
        self.original = target._set_index
        self.target = target
        self.torch = torch
        self.warp = warp
        self.kernel = kernel
        self.commands = {}

    def __call__(self, command_name, target_buffer, value, env_ids, joint_ids, full_data):
        collection = self.target._collection
        if (command_name != "position" or full_data or env_ids is not None
                or target_buffer is not collection._joint_pos_target
                or not isinstance(joint_ids, self.warp.array)
                or not isinstance(value, self.torch.Tensor) or not value.is_cuda
                or value.dtype != self.torch.float32 or not value.is_contiguous()):
            return self.original(command_name, target_buffer, value, env_ids, joint_ids, full_data)

        control = collection._control
        envs = control.resolve_env_ids(None)
        if not isinstance(envs, self.warp.array):
            return self.original(command_name, target_buffer, value, env_ids, joint_ids, full_data)
        key = (target_buffer.ptr, id(envs), envs.ptr, envs.shape, joint_ids.ptr, joint_ids.shape,
               id(value), value.data_ptr(), value.shape, value.device)
        item = self.commands.get(id(joint_ids))
        if item is None or item[0] != key:
            joints = control.resolve_joint_ids(joint_ids)
            shape = (envs.shape[0], joints.shape[0])
            control.assert_shape_and_dtype(value, shape, self.warp.float32, "target")
            try:
                command = self.warp.launch(
                    self.kernel(envs, joints), dim=shape, inputs=[value, envs, joints, False],
                    outputs=[target_buffer], device=collection.device, record_cmd=True,
                )
            except (AttributeError, TypeError, RuntimeError, ValueError) as exc:
                warnings.warn(f"Using Lab's original position command after Warp setup failed: {exc}", stacklevel=2)
                self.target._set_index = self.original
                return self.original(command_name, target_buffer, value, env_ids, joint_ids, full_data)
            # Hold the backing arrays until their command is replaced. Bound
            # retained storage for callers supplying new selectors every tick.
            if len(self.commands) >= 8:
                self.commands.clear()
            item = key, command, joints, (envs, joint_ids, value, target_buffer)
            self.commands[id(joint_ids)] = item
        _, command, joints, _ = item
        command.launch()
        control.stage_user_command(command_name, collection, envs, joints, None, None)


def prepare_commands(scene):
    import torch
    import warp as wp
    from isaaclab.actuators.actuator_collection import ActuatorTargetCommand, actuator_kernels
    from isaaclab.sensors.sensor_base import SensorBase, update_timestamp_kernel

    for sensor in scene.sensors.values():
        update = getattr(sensor.update, "__func__", None)
        kind = type(sensor)
        contact = (kind.__module__ == "isaaclab_physx.sensors.contact_sensor.contact_sensor"
                   and kind.__name__ == "ContactSensor" and update is kind.update)
        if (update is SensorBase.update or contact) and str(sensor.device).startswith("cuda"):
            sensor.update = SensorClock(sensor, wp, update_timestamp_kernel, contact=contact)
    for arm in scene.articulations.values():
        target = getattr(getattr(arm, "actuators", None), "target_command", None)
        if (type(target) is ActuatorTargetCommand and str(arm.device).startswith("cuda")
                and getattr(target._set_index, "__func__", None) is ActuatorTargetCommand._set_index):
            target._set_index = PositionCommands(target, torch, wp, actuator_kernels.write_2d_float_with_indices_kernel)
