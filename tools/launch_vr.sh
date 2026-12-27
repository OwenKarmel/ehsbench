#!/usr/bin/env bash
# Teleoperate an EHSBench task from the Quest with vr-leader-bench: the simulator follower (Arena's Python, one GPU)
# in the background, the leader bench (WebXR page for the Quest browser) in the foreground. Ctrl-C stops both.
#
#   tools/launch_vr.sh [task] [arm] [gpu]       e.g. tools/launch_vr.sh lift_tube right 0
#   MODE=demo tools/launch_vr.sh open_tube      start by watching the scripted policy (the headset's menu switches)
#
# Environment: MRROBO, INSPECT_ROBOTS (the demo's oracle, above). VRLB = vr-leader-bench checkout of its ehsbench-link branch (default ~/vr-leader-bench), ARENA = Isaac Lab
# Arena checkout with its .venv (default ~/IsaacLab-Arena). Check the GPU reservation first (gpu_check.py).
set -euo pipefail
task="${1:-lift_tube}"; arm="${2:-right}"; gpu="${3:-0}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VRLB="${VRLB:-$HOME/vr-leader-bench}"; ARENA="${ARENA:-$HOME/IsaacLab-Arena}"
# The scripted demo is MrRobo's EHSBench oracle: MrRobo's checkout and a directory holding inspect_robots (1.0.0).
MRROBO="${MRROBO:-$HOME/MrRobo}"; INSPECT_ROBOTS="${INSPECT_ROBOTS:-}"
policy_path="$MRROBO${INSPECT_ROBOTS:+:$INSPECT_ROBOTS}"
log="${LOG:-$here/logs/vr_follower.log}"; mkdir -p "$(dirname "$log")"
source "$VRLB/tools/isaacsim_ros2_env.sh" "$ARENA"

cams=(top "${arm}_wrist" side)
args=(); for c in "${cams[@]}"; do args+=(--camera "/follower/$c/image_raw/compressed"); done

# OpenBLAS threads (scipy) crash when Isaac Sim forks at startup: one thread.
OPENBLAS_NUM_THREADS=1 PYTHONPATH="$here:$VRLB:$policy_path${PYTHONPATH:+:$PYTHONPATH}" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" \
    "$ARENA/.venv/bin/python" -m ehsbench.vr_follower --task "$task" --arm "$arm" --cameras "${cams[@]}" \
    --mode "${MODE:-teleop}" >"$log" 2>&1 &
follower=$!
trap 'kill $follower 2>/dev/null; wait $follower 2>/dev/null' EXIT
echo "follower pid $follower (log: $log); waiting for the scene to build..."
until grep -q "following /leader" "$log" 2>/dev/null; do
    kill -0 $follower 2>/dev/null || { tail -30 "$log"; exit 1; }; sleep 2
done
cd "$VRLB"
# The leader draws the scene Isaac Sim sends (/follower/scene) with MuJoCo and numpy while a scripted demo plays.
PYTHONPATH="$VRLB:$here${PYTHONPATH:+:$PYTHONPATH}" "${LEADER_PYTHON:-$(dirname "$VRLB")/../../.venv/bin/python}" \
    -m vr_leader_bench.ros.leader --robot b601rs --hand "${HAND:-right}" "${args[@]}"
