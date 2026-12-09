# Source this to use Isaac Sim's bundled ROS 2 Jazzy (Python 3.12) without a system or conda ROS install:
#   source tools/isaacsim_ros2_env.sh [<Isaac Lab Arena checkout or its .venv>]
# Works for both the leader's venv and Isaac Lab Arena's .venv, so both sides share one ROS build.
_arena="${1:-${ISAACLAB_ARENA:-/data/owen/IsaacLab-Arena}}"
[ -d "$_arena/.venv" ] && _arena="$_arena/.venv"
_jazzy="$(ls -d "$_arena"/lib/python3.*/site-packages/isaacsim/exts/isaacsim.ros2.core/jazzy 2>/dev/null | head -n1)"
if [ -z "$_jazzy" ]; then
    echo "isaacsim_ros2_env.sh: no isaacsim.ros2.core/jazzy under $_arena" >&2
    return 1 2>/dev/null || exit 1
fi
export ROS_DISTRO=jazzy
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
export AMENT_PREFIX_PATH="$_jazzy${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"
export PYTHONPATH="$_jazzy/rclpy${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$_jazzy/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# The bundle's launch_testing pytest plugin is incompatible with current pytest.
export PYTEST_ADDOPTS="${PYTEST_ADDOPTS:+$PYTEST_ADDOPTS }-p no:launch_testing -p no:launch_ros"
unset _arena _jazzy
