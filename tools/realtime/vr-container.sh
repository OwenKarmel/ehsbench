#!/usr/bin/env bash
# Internal entry point. The launcher binds the checkouts and selects the GPU.
set -euo pipefail
root=/work/ehsbench
jazzy=/isaac-sim/exts/isaacsim.ros2.core/jazzy
export ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export AMENT_PREFIX_PATH="$jazzy${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"
export PYTHONPATH="/work/isaac-sim-accelerator:/work/isaac-camera-streams:$jazzy/rclpy:$root:/work/vrlb:/opt/mrrobo:$root/.cache/vr-python${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$jazzy/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$root"
camera_hz="${CAMERA_HZ:-30}"
stream_fps="${STREAM_FPS:-30}"
quality="${JPEG_QUALITY:-80}"
mbps="${JPEG_MBPS:-0}"
probe_env=()
prepare_probe() {
    local cache="$root/.cache/vr-browser"
    if [[ -d "$cache/python" ]]; then
        probe_env+=("PYTHONPATH=$cache/python:$PYTHONPATH" "PLAYWRIGHT_BROWSERS_PATH=$cache/ms"
                    "LD_LIBRARY_PATH=$cache/lib:$LD_LIBRARY_PATH")
    fi
    env "${probe_env[@]}" python -c 'from playwright.sync_api import sync_playwright' || {
        echo "Run tools/realtime/vr-docker.sh --prepare-browser to install Playwright and Chromium." >&2
        exit 2
    }
}
if [[ ${1:-} == --video-bench ]]; then
    shift
    for arg in "$@"; do
        case "$arg" in --browser|--xr) prepare_probe; break ;; esac
    done
    exec env "${probe_env[@]}" python /work/vrlb/tools/bench_video.py "$@"
fi
lab=("$root/tools/realtime/run.sh" "$ISAACLAB_PATH/isaaclab.sh" -p -m)
if [[ ${1:-} == --benchmark ]]; then
    shift
    exec "${lab[@]}" ehsbench.arena.benchmark_vr --camera-hz "$camera_hz" --jpeg-quality "$quality" --jpeg-mbps "$mbps" "$@"
fi
test_mode=
if [[ ${1:-} == --check ]]; then
    shift
    test_mode=teleop
    if [[ -n ${1:-} && $1 != --* ]]; then
        test_mode=$1
        shift
    fi
fi
usage() {
    echo "Usage: vr-docker.sh [--check [teleop|demo|switch|lift|visual|latency] [--browser] [--p95-video-ms MS] [--cycles N] [--save-frames NAME]] [--task NAME] [--renderer NAME] [--render-device DEVICE] [--rtx-tiled] [--rtx-cuda-pci ADDRESS] [--camera-hz HZ] [--stream-fps FPS] [--jpeg-quality N] [--jpeg-mbps M]" >&2
    exit 2
}
# Split leader and sensor options. All other live options go to the follower.
options=()
browser=0
frames=
task=lift_tube
while (($#)); do
    case "$1" in
        --browser) [[ -n $test_mode ]] || usage; browser=1; shift ;;
        --p95-video-ms)
            [[ -n $test_mode && ${2:-} =~ ^[0-9]+([.][0-9]+)?$ ]] || usage
            browser=1
            probe_env+=("VR_CHECK_P95_MS=$2")
            shift 2 ;;
        --cycles)
            [[ $test_mode == teleop && ${2:-} =~ ^([1-9]|1[0-9]|20)$ ]] || usage
            probe_env+=("VR_CHECK_CYCLES=$2")
            shift 2 ;;
        --rtx-tiled) options+=("$1"); shift ;;
        --save-frames)
            [[ -n $test_mode && ${2:-} =~ ^[a-zA-Z0-9_-]{1,64}$ ]] || usage
            frames=$2
            shift 2 ;;
        --camera-hz|--stream-fps|--jpeg-quality|--jpeg-mbps|--renderer|--render-device|--rtx-cuda-pci|--task)
            [[ $# -ge 2 ]] || usage
            case "$1" in
                --camera-hz) camera_hz=$2 ;;
                --stream-fps) stream_fps=$2 ;;
                --jpeg-quality) quality=$2 ;;
                --jpeg-mbps) mbps=$2 ;;
                --task) task=$2 ;;
                *) options+=("$1" "$2") ;;
            esac
            shift 2 ;;
        --camera-hz=*) camera_hz=${1#*=}; shift ;;
        --stream-fps=*) stream_fps=${1#*=}; shift ;;
        --jpeg-quality=*) quality=${1#*=}; shift ;;
        --jpeg-mbps=*) mbps=${1#*=}; shift ;;
        --task=*) task=${1#*=}; shift ;;
        *)
            [[ -z $test_mode ]] || usage
            options+=("$1")
            shift ;;
    esac
done
set -- --task "$task" "${options[@]}"
if [[ -n $test_mode ]]; then
    case "$test_mode" in teleop|demo|switch|lift) ;; latency|visual) browser=1 ;; *) usage ;; esac
    if [[ ${VR_STALL_MS:-0} != 0 ]]; then browser=1; fi
    VR_HOST=127.0.0.1
    if [[ $test_mode == switch ]]; then
        # Each menu action advances the episode number before the lift.
        [[ $task == lift_tube ]] || usage
        set -- "$@" --mode teleop --max-episodes 3
    elif [[ $test_mode == lift || $test_mode == latency || $test_mode == visual ]]; then
        [[ $task == lift_tube ]] || usage
        set -- "$@" --mode teleop --max-episodes 1
    else
        set -- "$@" --mode "$test_mode" --max-episodes 1
    fi
    # Browser checks are optional and run on this container's loopback.
    # Keep these libraries out of the live leader and the Kit interpreter.
    if [[ -n $frames ]]; then
        if [[ -e ".cache/vr-check/$frames.zip" ]]; then
            echo "Choose a new name for --save-frames. $frames.zip already exists." >&2
            exit 2
        fi
        probe_env+=("VR_SAVE_FRAMES=$frames")
    fi
    if [[ $browser == 1 ]]; then
        prepare_probe
        probe_env+=(VR_CHECK_BROWSER=1)
    fi
    export CAMERA_HZ="$camera_hz" STREAM_FPS="$stream_fps" VR_CHECK_TASK="$task"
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
python -m vr_leader_bench.ros.leader --require-follower --host "$VR_HOST" --vr-port "$VR_PORT" \
    --vr-local-port "$VR_LOCAL_PORT" --robot b601rs --stream-fps "$stream_fps" "${camera_args[@]}" &
leader=$!
"${lab[@]}" ehsbench.vr_follower --renderer stage --arm both --seed 0 \
    --camera-hz "$camera_hz" --jpeg-quality "$quality" --jpeg-mbps "$mbps" "$@" &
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
    env "${probe_env[@]}" python tools/realtime/check_vr.py "$test_mode" "$camera_hz" &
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
