#!/usr/bin/env bash
# Run a command in the EHSBench image (docker/ehsbench.Dockerfile: Arena's image with ehsbench installed as an Arena
# plugin), with this checkout mounted over the installed one, from Arena's root (/workspaces/isaaclab_arena) and its
# Python. Check and book the GPU first (gpucal list / gpucal add).
#
#   tools/arena.sh python -m ehsbench.arena.catalog --run --tasks lift_tube --seeds 0 1 --out /work/ehsbench/logs/eval
#   tools/arena.sh python isaaclab_arena/evaluation/policy_runner.py --policy_type zero_action \
#       --num_episodes 1 --seed 3 --output_base_dir /work/ehsbench/logs/arena \
#       --env_spec /work/ehsbench/ehsbench/arena/tasks/lift_tube.yaml
#   tools/arena.sh python -m pytest -q /work/ehsbench/tests
#
# Environment: EHSBENCH_IMAGE (default ehsbench-arena:latest), GPU (default all), EHSBENCH_CACHE (generated USDs,
# default .cache in this checkout; mounted at /work/cache), EXTRA_PYTHONPATH (prepended, mounted at
# /work/extra). Outputs written under /work/ehsbench land in this checkout.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
image="${EHSBENCH_IMAGE:-ehsbench-arena:latest}"
cache="${EHSBENCH_CACHE:-$here/.cache}"; mkdir -p "$cache"
mounts=(-v "$here:/work/ehsbench" -v "$cache:/work/cache")
pythonpath=/work/ehsbench
if [[ -n "${EXTRA_PYTHONPATH:-}" ]]; then
    mounts+=(-v "$EXTRA_PYTHONPATH:/work/extra:ro"); pythonpath="/work/extra:$pythonpath"
fi
tty=(); [[ -t 1 ]] && tty=(-it)
# The image's entrypoint runs the command as a user with the host's ids (files written to mounts stay ours), as one
# bash -c string.
exec docker run --rm "${tty[@]}" --gpus "${GPU:-all}" --shm-size 4g --name "ehsbench-arena-$$" \
    "${mounts[@]}" -e PYTHONPATH="$pythonpath" -e EHSBENCH_CACHE=/work/cache -e PYTHONDONTWRITEBYTECODE=1 \
    -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=YES -e WORKDIR=/workspaces/isaaclab_arena \
    -e DOCKER_RUN_USER_ID="$(id -u)" -e DOCKER_RUN_USER_NAME="$(id -un)" \
    -e DOCKER_RUN_GROUP_ID="$(id -g)" -e DOCKER_RUN_GROUP_NAME="$(id -gn)" \
    -w /workspaces/isaaclab_arena "$image" "cd /workspaces/isaaclab_arena && $(printf '%q ' "$@")"
