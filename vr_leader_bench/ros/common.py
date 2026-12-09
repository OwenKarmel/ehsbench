"""What the VR leader arm and its followers agree on over ROS 2. Spelled out in docs/ROS_CONTRACT.md.

The leader is the virtual leader arm on the bench (ros/leader.py). A follower is anything that moves an arm
to the leader's joints: the MuJoCo reference simulation, an Isaac Lab Arena environment, the echo follower
(followers/echo.py) or a real arm under its ROS 2 driver. They share only standard message types:

    /leader/joint_states           sensor_msgs/JointState     leader -> follower, at 50 Hz
    /follower/joint_states         sensor_msgs/JointState     follower -> leader (optional)
    /follower/<camera>/image_raw/compressed                  follower -> leader (or image_raw, sensor_msgs/Image)
    /teleop/command                std_msgs/String            leader -> follower: "start", "finish", "discard"
    /teleop/status                 std_msgs/String (JSON)     follower -> leader: episode state for the status board

Joint names, order and units are the robot profile's (robots/so101.py, robots/b601.py, robots/b601rs.py): the arm joints in
radians, then the gripper in the follower's units.
"""

from __future__ import annotations

import json

import numpy as np

LEADER_TOPIC = "/leader/joint_states"
FOLLOWER_TOPIC = "/follower/joint_states"
COMMAND_TOPIC = "/teleop/command"
STATUS_TOPIC = "/teleop/status"
STATUS_STATES = ("ready", "running", "result")  # /teleop/status "state" values a follower reports


def camera_topic(name: str) -> str:
    return f"/follower/{name}/image_raw/compressed"


def sensor_qos():
    """Best effort, newest only: what camera drivers publish with. Also receives from reliable publishers."""
    from rclpy.qos import qos_profile_sensor_data

    return qos_profile_sensor_data


def joint_state(node, names, positions):
    from sensor_msgs.msg import JointState

    message = JointState()
    message.header.stamp = node.get_clock().now().to_msg()
    message.name = list(names)
    message.position = [float(value) for value in positions]
    return message


def positions_by_name(message, names) -> np.ndarray | None:
    """The positions of ``names`` from a JointState, in that order, or None if one is missing."""
    index = {name: i for i, name in enumerate(message.name)}
    if not all(name in index for name in names) or len(message.position) < len(message.name):
        return None
    return np.array([message.position[index[name]] for name in names], dtype=float)


def string_message(payload) -> object:
    from std_msgs.msg import String

    message = String()
    message.data = payload if isinstance(payload, str) else json.dumps(payload, separators=(",", ":"))
    return message


def image_to_jpeg(message, quality: int = 80) -> bytes | None:
    """JPEG bytes from a sensor_msgs/CompressedImage or Image, or None if the encoding is not understood."""
    import cv2

    if hasattr(message, "format"):  # CompressedImage
        if "jpeg" in message.format.lower() or "jpg" in message.format.lower():
            return bytes(message.data)
        image = cv2.imdecode(np.frombuffer(bytes(message.data), np.uint8), cv2.IMREAD_COLOR)
    else:
        encoding = message.encoding.lower()
        raw = np.frombuffer(bytes(message.data), np.uint8)
        try:
            rows = raw.reshape(message.height, message.step)
        except ValueError:
            return None
        if encoding in ("rgb8", "bgr8"):
            image = rows[:, : message.width * 3].reshape(message.height, message.width, 3)
            if encoding == "rgb8":
                image = image[..., ::-1]
        elif encoding in ("mono8", "8uc1"):
            image = rows[:, : message.width]
        elif encoding in ("yuv422", "yuyv", "yuv422_yuy2"):
            image = cv2.cvtColor(rows[:, : message.width * 2].reshape(message.height, message.width, 2), cv2.COLOR_YUV2BGR_YUYV)
        else:
            return None
    if image is None:
        return None
    ok, encoded = cv2.imencode(".jpg", np.ascontiguousarray(image), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return encoded.tobytes() if ok else None
