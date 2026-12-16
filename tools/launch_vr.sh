#!/usr/bin/env bash
# Teleoperate an EHSBench task from the Quest with vr-leader-bench: the simulator follower (Arena's Python, one GPU)
# in the background, the leader bench (WebXR page for the Quest browser) in the foreground. Ctrl-C stops both.
#
#   tools/launch_vr.sh [task] [arm] [gpu]       e.g. tools/launch_vr.sh lift_tube both 0
#
# Environment: VRLB = vr-leader-bench checkout with two-arm and spectator support (default ~/vr-leader-bench), ARENA = Isaac Lab
# Arena checkout with its .venv (default ~/IsaacLab-Arena). Check the GPU reservation first.
set -euo pipefail
task="${1:-lift_tube}"; arm="${2:-both}"; gpu="${3:-0}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VRLB="${VRLB:-$HOME/vr-leader-bench}"; ARENA="${ARENA:-$HOME/IsaacLab-Arena}"
if [[ ! -f "$VRLB/vr_leader_bench/ros/video.py" ]] ||
   ! grep -qs -- '--require-follower' "$VRLB/vr_leader_bench/ros/leader.py"; then
    echo "Set VRLB to the matching vr-leader-bench with --require-follower and --stream-fps support." >&2
    exit 2
fi
log="${LOG:-$here/logs/vr_follower.log}"; mkdir -p "$(dirname "$log")"
source "$VRLB/tools/isaacsim_ros2_env.sh" "$ARENA"
export PYTHONPATH="${ISAAC_CAMERAS_ROOT:-$here/../isaac-camera-streams}${PYTHONPATH:+:$PYTHONPATH}"

# Keep camera selection independent of the physics implementation.
default_cameras="top ${arm}_wrist side"
if [[ $arm == both ]]; then default_cameras="top left_wrist right_wrist side"; fi
read -ra cams <<<"${CAMERAS-$default_cameras}"
launcher=()
renderer=isaac
if [[ ${REALTIME:-0} == 1 ]]; then
    launcher=("$here/tools/realtime/run.sh")
    renderer=stage
fi
render_args=(--renderer "${RENDERER:-$renderer}")
if [[ -n ${RENDER_DEVICE:-} ]]; then render_args+=(--render-device "$RENDER_DEVICE"); fi
if [[ -n ${RTX_CUDA_PCI:-} ]]; then render_args+=(--rtx-cuda-pci "$RTX_CUDA_PCI"); fi
if [[ ${RTX_TILED:-0} == 1 ]]; then render_args+=(--rtx-tiled); fi
args=(); for c in "${cams[@]}"; do args+=(--camera "/follower/$c/image_raw/compressed"); done

PYTHONPATH="$here:$VRLB${PYTHONPATH:+:$PYTHONPATH}" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" \
    "${launcher[@]}" "$ARENA/.venv/bin/python" -m ehsbench.vr_follower --task "$task" --arm "$arm" "${render_args[@]}" \
    --mode "${MODE:-teleop}" --camera-hz "${CAMERA_HZ:-30}" --jpeg-quality "${JPEG_QUALITY:-80}" \
    --jpeg-mbps "${JPEG_MBPS:-0}" --cameras "${cams[@]}" >"$log" 2>&1 &
follower=$!
trap 'kill $follower 2>/dev/null; wait $follower 2>/dev/null' EXIT
echo "follower pid $follower (log: $log); waiting for the scene to build..."
until grep -q "following /leader" "$log" 2>/dev/null; do
    kill -0 $follower 2>/dev/null || { tail -30 "$log"; exit 1; }; sleep 2
done
cd "$VRLB"
PYTHONPATH="$VRLB${PYTHONPATH:+:$PYTHONPATH}" "${LEADER_PYTHON:-$(dirname "$VRLB")/../../.venv/bin/python}" \
    -m vr_leader_bench.ros.leader --require-follower --robot b601rs --hand "${HAND:-right}" --stream-fps "${STREAM_FPS:-30}" "${args[@]}"
