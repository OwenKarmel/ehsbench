#!/usr/bin/env bash
# Run the simulated two-arm VR stack in the pinned Arena image. Reserve the
# GPU first. The WebXR server listens on loopback unless VR_HOST is set.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$root/tools/realtime/integrations.sh"
image="${ARENA_IMAGE:-isaaclab_arena:a72262a0f1}"
vrlb="${VRLB:-$HOME/vr-leader-bench}"
mrrobo="${MRROBO:-$HOME/MrRobo}"
cache="${EHSBENCH_HOST_CACHE:-$root/.cache}"
# Docker cannot create a nested mount point through a read-only bind.
# Keep the empty mount point in a fresh checkout even with an external cache.
mkdir -p "$root/.cache" "$cache"
cache="$(realpath "$cache")"
if [[ ${1:-} == --prepare-browser ]]; then
    exec "$root/tools/realtime/vr-browser.sh" "$cache" "$image"
fi
if [[ ${1:-} != --video-bench && ${1:-} != --replay-video && ! -f "$mrrobo/mrrobo/embodiments/ehsbench_oracle.py" ]] ||
   [[ ${1:-} != --check-policy && ! -f "$vrlb/vr_leader_bench/vr/stage.py" ]]; then
    echo "Set VRLB and MRROBO to the spectator-enabled vr-leader-bench and MrRobo checkouts." >&2
    exit 2
fi
if [[ ${1:-} != --benchmark && ${1:-} != --prepare && ${1:-} != --check-policy && ! -f "$vrlb/vr_leader_bench/ros/video.py" ]]; then
    echo "Set VRLB to a vr-leader-bench checkout with the independent video publisher (--stream-fps)." >&2
    exit 2
fi
case "${1:-}" in
    --benchmark|--prepare|--check-policy|--replay-video|--video-bench) ;;
    *)
        if ! grep -qs -- '--require-follower' "$vrlb/vr_leader_bench/ros/leader.py"; then
            echo "Set VRLB to the matching vr-leader-bench with --require-follower for synchronized resets." >&2
            exit 2
        fi ;;
esac
# Keep the supplemental Python wheels separate from Kit and its dependencies.
if [[ ! -e "$cache/vr-python/.ready" ]]; then
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= \
        -v "$cache:/cache" \
        --entrypoint bash "$image" -ec '
            uv pip install --no-deps --target /cache/vr-python --link-mode copy \
                opencv-python-headless==4.11.0.86 inspect-robots==1.0.0
            touch /cache/vr-python/.ready'
fi
if [[ ${1:-} == --prepare ]]; then exit 0; fi
if [[ ${1:-} == --replay-video ]]; then
    if [[ ! ${2:-} =~ ^[a-zA-Z0-9_-]{1,64}$ || ! -f "$cache/vr-check/$2.zip" ]]; then
        echo "Use --replay-video NAME with an existing --save-frames recording." >&2
        exit 2
    fi
    # Only the loopback HTTP listener must be reachable by adb reverse.
    # Mount one recording. The replay never starts ROS or a robot node.
    recording="$cache/vr-check/$2.zip"
    shift 2
    exec docker run --rm --init --network host --no-healthcheck --read-only --tmpfs /tmp \
        --user "$(id -u):$(id -g)" --cap-drop=ALL -e HOME=/tmp -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= \
        -v "$recording:/replay.zip:ro" -v "$root/tools/realtime/vr_replay.py:/vr_replay.py:ro" \
        -v "$cache/vr-python:/vr-python:ro" -v "$vrlb:/work/vrlb:ro" \
        -e PYTHONPATH=/work/vrlb:/vr-python -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
        --entrypoint python "$image" /vr_replay.py /replay.zip --port "${VR_LOCAL_PORT:-8442}" "$@"
fi
if [[ ${1:-} == --video-bench ]]; then
    # This sends controller messages to a real ROS leader. Isolate both
    # directions from other ROS participants, even on the local machine.
    cpus=()
    if [[ -n ${VR_BROWSER_CPUS:-} ]]; then cpus=(--cpuset-cpus "$VR_BROWSER_CPUS"); fi
    exec docker run --rm --init --network none --no-healthcheck --shm-size=1g "${cpus[@]}" \
        -e NVIDIA_VISIBLE_DEVICES=void -e CUDA_VISIBLE_DEVICES= \
        "${integration_mounts[@]}" -v "$root:/work/ehsbench:ro" -v "$cache:/work/ehsbench/.cache:ro" -v "$vrlb:/work/vrlb:ro" \
        -e ROS_DOMAIN_ID=172 -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
        -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
        -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
        --entrypoint /work/ehsbench/tools/realtime/vr-container.sh "$image" "$@"
fi
if [[ ${1:-} == --check-policy ]]; then
    shift
    exec docker run --rm --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
        "${integration_mounts[@]}" -v "$root:/work/ehsbench:ro" -v "$cache:/work/ehsbench/.cache:ro" -v "$mrrobo:/opt/mrrobo:ro" \
        -w /work/ehsbench -e PYTHONPATH=/work/isaac-sim-accelerator:/work/isaac-camera-streams:/work/ehsbench:/opt/mrrobo:/work/ehsbench/.cache/vr-python \
        -e EHSBENCH_REALTIME=/work/ehsbench/.cache/realtime -e EHSBENCH_NATIVE_IK -e PYTHONDONTWRITEBYTECODE=1 \
        -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OMP_NUM_THREADS=1 --entrypoint python "$image" \
        -m ehsbench.arena.check_policy "$@"
fi
if [[ ${OMNI_KIT_ACCEPT_EULA:-} != YES ]]; then
    echo "Set OMNI_KIT_ACCEPT_EULA=YES if you accept the NVIDIA Omniverse Kit EULA." >&2
    exit 2
fi
network=host
if [[ ${1:-} == --check || ${1:-} == --benchmark ]]; then
    network=bridge
fi
# A named check lets a CPU browser container join its loopback via
# --network container:NAME. No simulation or ROS port needs to be exposed.
name=()
if [[ -n ${VR_CONTAINER_NAME:-} ]]; then name=(--name "$VR_CONTAINER_NAME"); fi
source "$root/tools/realtime/runtime-cache.sh"
exec docker run --rm --init "${name[@]}" "${runtime_mounts[@]}" --gpus all --shm-size=4g --no-healthcheck --network "$network" \
    "${integration_mounts[@]}" -v "$root:/work/ehsbench:ro" -v "$cache:/work/ehsbench/.cache" \
    -v "$vrlb:/work/vrlb:ro" -v "$mrrobo:/opt/mrrobo:ro" -w /tmp \
    -e ISAAC_ACCELERATOR_CROSS_ARM -e ISAAC_ACCELERATOR_SEAL \
    -e EHSBENCH_DISABLE_VIEWPORT -e EHSBENCH_PHYSX -e EHSBENCH_RENDER_GPU -e NVIDIA_DRIVER_CAPABILITIES=all -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
    -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
    -e CAMERA_HZ -e STREAM_FPS -e JPEG_QUALITY -e JPEG_MBPS -e VR_INPUT_HZ -e VR_EYE_SIZE -e VR_BROWSER_CPUS \
    -e VR_RTT_MS -e VR_DOWN_MBPS -e VR_STALL_MS -e VR_SYNC_PANELS -e VR_VIDEO_CADENCE -e VR_BROWSER_GPU -e VR_HEADSET_REPORT \
    -e VR_WRIST_LAYOUT -e VR_VISUAL_BIAS_MM \
    -e VR_HOST="${VR_HOST:-127.0.0.1}" -e VR_PORT="${VR_PORT:-8443}" -e VR_LOCAL_PORT="${VR_LOCAL_PORT:-8442}" \
    -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-137}" -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST \
    -e OMNI_KIT_ACCEPT_EULA -e OMNI_KIT_ALLOW_ROOT=1 -e OMNI_KIT_DISABLE_CREDENTIALS=1 -e OMNICLIENT_NOHUB=1 \
    -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
    -e PYTHONUNBUFFERED=1 -e PYTHONDONTWRITEBYTECODE=1 \
    --entrypoint /work/ehsbench/tools/realtime/vr-container.sh "$image" "$@"
