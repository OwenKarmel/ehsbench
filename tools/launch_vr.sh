#!/usr/bin/env bash
# Teleoperate an EHSBench task from the Quest with vr-leader-bench: the simulator follower (Arena's Python, one GPU)
# in the background, the leader bench (WebXR page for the Quest browser) in the foreground. Ctrl-C stops both.
#
#   tools/launch_vr.sh [task] [arm] [gpu]       e.g. tools/launch_vr.sh lift_tube right 0
#
# Environment: VRLB = vr-leader-bench checkout of its ehsbench-link branch (default ~/vr-leader-bench), ARENA = Isaac Lab
# Arena checkout with its .venv (default ~/IsaacLab-Arena). Check the GPU reservation first (gpu_check.py).
set -euo pipefail
task="${1:-lift_tube}"; arm="${2:-right}"; gpu="${3:-0}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VRLB="${VRLB:-$HOME/vr-leader-bench}"; ARENA="${ARENA:-$HOME/IsaacLab-Arena}"
log="${LOG:-$here/logs/vr_follower.log}"; mkdir -p "$(dirname "$log")"
source "$VRLB/tools/isaacsim_ros2_env.sh" "$ARENA"

# Keep acceleration confined to the follower process.
follower_python=("$ARENA/.venv/bin/python")
case "${EHSBENCH_PHYSX:-stock}" in
    stock) ;;
    accelerated)
        follower_python=(env ISAAC_PHYSX_BACKEND=accelerated "${follower_python[@]}" -m isaac_sim_accelerator --lab)
        ;;
    *) echo "Set EHSBENCH_PHYSX to stock or accelerated." >&2; exit 2 ;;
esac

cams=(top "${arm}_wrist" side)
args=(); for c in "${cams[@]}"; do args+=(--camera "/follower/$c/image_raw/compressed"); done

PYTHONPATH="$here:$VRLB${PYTHONPATH:+:$PYTHONPATH}" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" \
    "${follower_python[@]}" -m ehsbench.vr_follower --task "$task" --arm "$arm" --cameras "${cams[@]}" >"$log" 2>&1 &
follower=$!
trap 'kill $follower 2>/dev/null; wait $follower 2>/dev/null' EXIT
echo "follower pid $follower (log: $log); waiting for the scene to build..."
until grep -q "following /leader" "$log" 2>/dev/null; do
    kill -0 $follower 2>/dev/null || { tail -30 "$log"; exit 1; }; sleep 2
done
cd "$VRLB"
PYTHONPATH="$VRLB${PYTHONPATH:+:$PYTHONPATH}" "${LEADER_PYTHON:-$(dirname "$VRLB")/../../.venv/bin/python}" \
    -m vr_leader_bench.ros.leader --robot b601rs --hand "${HAND:-right}" "${args[@]}"
