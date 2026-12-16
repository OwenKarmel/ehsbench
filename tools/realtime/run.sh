#!/usr/bin/env bash
# Preserve the existing EHSBench interface and keep stock Isaac Lab independent.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
accel="${ISAAC_ACCELERATOR_ROOT:-$root/../isaac-sim-accelerator}"
cameras="${ISAAC_CAMERAS_ROOT:-$root/../isaac-camera-streams}"
export PYTHONPATH="$root:$accel:$cameras${PYTHONPATH:+:$PYTHONPATH}"
export EHSBENCH_REALTIME="${EHSBENCH_REALTIME_DIR:-$root/.cache/realtime}"
if (( $# == 0 )); then set -- python -m ehsbench.arena.benchmark; fi
case "${EHSBENCH_PHYSX:-accelerated}" in
    stock)
        if [[ $1 != --lab ]]; then exec "$@"; fi
        ;;
    accelerated)
        if [[ ! -r "$EHSBENCH_REALTIME/libehsbench.so" ]]; then
            echo "Missing $EHSBENCH_REALTIME/libehsbench.so. Run python tools/realtime/build.py first." >&2
            exit 1
        fi
        ;;
    *) echo "Set EHSBENCH_PHYSX to accelerated or stock." >&2; exit 2 ;;
esac
export ISAAC_ACCELERATOR_DIR="$EHSBENCH_REALTIME"
export ISAAC_PHYSX_BACKEND="${EHSBENCH_PHYSX:-accelerated}"
if [[ ! -d "$accel/isaac_sim_accelerator" ]] && ! python3 -c 'import isaac_sim_accelerator' 2>/dev/null; then
    if [[ $ISAAC_PHYSX_BACKEND == stock ]]; then
        shift
        exec "${ISAACLAB_PATH:?Set ISAACLAB_PATH}/isaaclab.sh" -p "$@"
    fi
    echo "Install isaac-sim-accelerator or set EHSBENCH_PHYSX=stock." >&2
    exit 1
fi
exec python3 -m isaac_sim_accelerator "$@"
