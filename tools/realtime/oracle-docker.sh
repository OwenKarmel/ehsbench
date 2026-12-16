#!/usr/bin/env bash
# Run an official simulated Harbor policy, including its camera frame store.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$root/tools/realtime/integrations.sh"
image="${ARENA_IMAGE:-isaaclab_arena:a72262a0f1}"
mrrobo="${MRROBO:-$HOME/MrRobo}"
cache="${EHSBENCH_HOST_CACHE:-$root/.cache}"
# Docker cannot create a nested mount point through a read-only bind.
# Keep the empty mount point in a fresh checkout even with an external cache.
mkdir -p "$root/.cache" "$cache"
cache="$(realpath "$cache")"
if [[ ! -f "$mrrobo/mrrobo/harbor/oracle_episode.py" ]]; then
    echo "Set MRROBO to a MrRobo checkout containing the Harbor oracle." >&2
    exit 2
fi
if [[ ! -e "$cache/oracle-python/.ready" ]]; then
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$cache:/cache" \
        --entrypoint bash "$image" -ec '
            uv pip install --no-deps --target /cache/oracle-python --link-mode copy \
                inspect-robots==1.0.0 inspect-robots-agent==0.30.0 inspect-robots-isaacsim==0.1.1
            touch /cache/oracle-python/.ready'
fi
if [[ ${1:-} == --prepare ]]; then exit 0; fi
launcher=(/work/ehsbench/tools/realtime/run.sh --lab)
if [[ ${1:-} == --baseline ]]; then
    shift
    launcher=(/bin/bash -c 'exec "$ISAACLAB_PATH/isaaclab.sh" -p "$@"' bash)
fi
task="${1:?Supply a task name followed by --out and a directory under .cache}"
shift
if [[ ! "$task" =~ ^[[:alnum:]_]+$ || ! -f "$mrrobo/harbor/droid/$task/environment/scene.json" ]]; then
    echo "Unknown DROID task $task" >&2
    exit 2
fi
if [[ ${OMNI_KIT_ACCEPT_EULA:-} != YES ]]; then
    echo "Set OMNI_KIT_ACCEPT_EULA=YES if you accept the NVIDIA Omniverse Kit EULA." >&2
    exit 2
fi
source "$root/tools/realtime/runtime-cache.sh"
dir="/opt/mrrobo/harbor/droid/$task"
exec docker run --rm --init "${runtime_mounts[@]}" --gpus all --shm-size=4g --no-healthcheck \
    "${integration_mounts[@]}" -v "$root:/work/ehsbench:ro" -v "$cache:/work/ehsbench/.cache" -v "$mrrobo:/opt/mrrobo:ro" \
    -w /work/ehsbench -e PYTHONPATH=/work/isaac-sim-accelerator:/work/isaac-camera-streams:/work/ehsbench:/opt/mrrobo:/work/ehsbench/.cache/oracle-python \
    -e EHSBENCH_WARP_COMMANDS -e EHSBENCH_DISABLE_VIEWPORT -e EHSBENCH_ON_DEMAND_FABRIC \
    -e EHSBENCH_PREFILL_LAYOUTS -e EHSBENCH_CONTROL_GRAPH -e EHSBENCH_PHYSX -e NVIDIA_DRIVER_CAPABILITIES=all -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
    -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" -e MRROBO_TASK_DIR="$dir" \
    -e MRROBO_LAYOUT_CACHE=/work/ehsbench/.cache/layouts -e ARENA_ROOT=/workspaces/isaaclab_arena \
    -e OMNI_KIT_ACCEPT_EULA -e OMNI_KIT_ALLOW_ROOT=1 -e OMNI_KIT_DISABLE_CREDENTIALS=1 -e OMNICLIENT_NOHUB=1 \
    -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
    -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint "${launcher[0]}" "$image" "${launcher[@]:1}" -m ehsbench.arena.benchmark_oracle "$dir" "$@"
