#!/usr/bin/env bash
# Run from the Linux host using the Arena image used for the replay tests.
# Check the shared GPU calendar and reserve the GPU before running a simulation.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$root/tools/realtime/integrations.sh"
image="${ARENA_IMAGE:-isaaclab_arena:a72262a0f1}"
cache="${EHSBENCH_HOST_CACHE:-$root/.cache}"
# Docker cannot create a nested mount point through a read-only bind.
# Keep the empty mount point in a fresh checkout even with an external cache.
mkdir -p "$root/.cache" "$cache"
cache="$(realpath "$cache")"
args=(--rm --shm-size=4g --no-healthcheck
    "${integration_mounts[@]}" -v "$root:/work/ehsbench:ro" -v "$cache:/work/ehsbench/.cache"
    -w /work/ehsbench -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/work/isaac-sim-accelerator:/work/isaac-camera-streams:/work/ehsbench
    -e ISAAC_ACCELERATOR_CROSS_ARM -e ISAAC_ACCELERATOR_SEAL
    -e EHSBENCH_DISABLE_VIEWPORT -e EHSBENCH_PHYSX -e NVIDIA_DRIVER_CAPABILITIES=all -e CUDA_DEVICE_ORDER=PCI_BUS_ID
    -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}")
if [[ ${1:-} == --build ]]; then
    shift
    exec docker run "${args[@]}" --user "$(id -u):$(id -g)" -e HOME=/tmp --entrypoint python \
        "$image" tools/realtime/build.py --cache .cache/realtime-build "$@"
fi
if [[ ${1:-} == --contact-probe || ${1:-} == --contact-audit ]]; then
    module=tools.realtime.contact_probe
    if [[ $1 == --contact-audit ]]; then module=ehsbench.arena.contact_audit; fi
    shift
    exec docker run "${args[@]}" --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
        --entrypoint python "$image" -m "$module" "$@"
fi
args+=(--gpus all)
if [[ ${1:-} == --preflight ]]; then
    shift
    exec docker run "${args[@]}" --entrypoint python "$image" tools/realtime/preflight.py "$@"
fi
if [[ ${1:-} == --render-devices ]]; then
    exec docker run "${args[@]}" -e MUJOCO_GL=egl -e PYOPENGL_PLATFORM=egl --entrypoint python "$image" \
        -m ehsbench.egl_devices
fi
if [[ ${1:-} == --test-kernels ]]; then
    exec docker run "${args[@]}" --entrypoint /bin/bash "$image" -ec '
        .cache/realtime/test-correlation
        .cache/realtime/test-patches
        .cache/realtime/test-projections
        .cache/realtime/test-tree
        tools/realtime/run.sh .cache/realtime/test-partitions
        echo "Ordered CUDA graph replay passed"'
fi
source "$root/tools/realtime/runtime-cache.sh"
args+=("${runtime_mounts[@]}")
prefix=(tools/realtime/run.sh)
if [[ ${1:-} == --baseline ]]; then
    shift
    prefix=()
fi
module=ehsbench.arena.benchmark
if [[ ${1:-} == --lab-task ]]; then
    shift
    module=ehsbench.arena.benchmark_lab
elif [[ ${1:-} == --reset-series ]]; then
    shift
    module=ehsbench.arena.reset_series
fi
cmd=("${prefix[@]}" /bin/bash -c 'exec "$ISAACLAB_PATH/isaaclab.sh" -p -m "$@"' bash "$module")
if [[ $module == ehsbench.arena.benchmark_lab && ${#prefix[@]} -gt 0 ]]; then
    cmd=("${prefix[@]}" --lab -m "$module")
fi
exec docker run "${args[@]}" --entrypoint "${cmd[0]}" \
    -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
    -e OMNI_KIT_ACCEPT_EULA -e OMNI_KIT_ALLOW_ROOT=1 -e OMNI_KIT_DISABLE_CREDENTIALS=1 \
    -e OMNICLIENT_NOHUB=1 -e PYTHONUNBUFFERED=1 "$image" \
    "${cmd[@]:1}" "$@"
