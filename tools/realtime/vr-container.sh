#!/usr/bin/env bash
# Internal entry point. The launcher binds the checkouts and selects the GPU.
set -euo pipefail
root=/work/ehsbench
jazzy=/isaac-sim/exts/isaacsim.ros2.core/jazzy
export ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export AMENT_PREFIX_PATH="$jazzy${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"
export PYTHONPATH="$jazzy/rclpy:$root:/work/vrlb:/opt/mrrobo:$root/.cache/vr-python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$jazzy/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$root"
lab=("$root/tools/realtime/run.sh" "$ISAACLAB_PATH/isaaclab.sh" -p -m)
if [[ ${1:-} == --benchmark ]]; then
    shift
    exec "${lab[@]}" ehsbench.arena.benchmark_vr "$@"
fi
test_mode=
if [[ ${1:-} == --check ]]; then
    shift
    test_mode=teleop
    if [[ -n ${1:-} && $1 != --* ]]; then
        test_mode=$1
        shift
    fi
    usage() {
        echo "Usage: vr-docker.sh --check [teleop|demo|switch|lift] [--renderer NAME] [--render-device DEVICE] [--camera-hz HZ]" >&2
        exit 2
    }
    case "$test_mode" in teleop|demo|switch|lift) ;; *) usage ;; esac
    render_options=()
    check_hz=8
    while (($#)); do
        [[ $# -ge 2 && ( $1 == --renderer || $1 == --render-device || $1 == --camera-hz ) ]] || usage
        if [[ $1 == --camera-hz ]]; then check_hz=$2; fi
        render_options+=("$1" "$2")
        shift 2
    done
    VR_HOST=127.0.0.1
    if [[ $test_mode == switch ]]; then
        # Each menu action advances the episode number before the lift.
        set -- --mode teleop --task lift_tube --max-episodes 3
    elif [[ $test_mode == lift ]]; then
        set -- --mode teleop --task lift_tube --max-episodes 1
    else
        set -- --mode "$test_mode" --task lift_tube --max-episodes 1
    fi
    set -- "$@" "${render_options[@]}"
fi
python tools/realtime/preflight.py
# The Jazzy library directory contains a different libcrypto from the one
# required by /usr/bin/openssl. Let the bridge prepare its usual certificate
# with the system libraries before starting either ROS process.
env -u LD_LIBRARY_PATH python -c '
import os
from vr_leader_bench.vr.server import self_signed_certificate
if self_signed_certificate(os.environ["VR_HOST"]) is None:
    print("HTTPS unavailable. The loopback HTTP listener is still available.", flush=True)
'
camera_args=()
for camera in top left_wrist right_wrist side; do
    camera_args+=(--camera "/follower/$camera/image_raw/compressed")
done
# Only the simulator process loads the CUDA adapter. The leader has no
# hardware follower or motor interface and uses this container's ROS domain.
python -m vr_leader_bench.ros.leader --host "$VR_HOST" --vr-port "$VR_PORT" \
    --vr-local-port "$VR_LOCAL_PORT" --robot b601rs "${camera_args[@]}" &
leader=$!
"${lab[@]}" ehsbench.vr_follower --renderer stage --arm both --seed 0 "$@" &
follower=$!
children=("$leader" "$follower")
cleanup() {
    trap - EXIT TERM INT
    kill -TERM "${children[@]}" 2>/dev/null || true
    wait "${children[@]}" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
if [[ -n $test_mode ]]; then
    python tools/realtime/check_vr.py "$test_mode" "$check_hz" &
    client=$!
    children+=("$client")
    wait -n -p done_pid "${children[@]}"
    if [[ $done_pid == "$client" ]]; then
        # Let the follower close Kit normally after the result screen.
        wait -n -p done_pid "$leader" "$follower"
        [[ $done_pid == "$follower" ]]
    elif [[ $done_pid == "$follower" ]]; then
        wait "$client"
    else
        echo "VR leader exited before the simulation check" >&2
        exit 1
    fi
else
    wait -n "${children[@]}"
fi
