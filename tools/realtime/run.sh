#!/usr/bin/env bash
# In the Arena environment, wrap the usual Python command. Nothing is
# installed into Isaac Sim or enabled for other processes.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
dir="${EHSBENCH_REALTIME_DIR:-$root/.cache/realtime}"
for file in libehsbench.so mesh.cubin solver.cubin midphase.cubin; do
    if [[ ! -r "$dir/$file" ]]; then
        echo "Missing $dir/$file. Run python tools/realtime/build.py first." >&2
        exit 1
    fi
done
export EHSBENCH_REALTIME="$dir"
export LD_PRELOAD="$dir/libehsbench.so${LD_PRELOAD:+:$LD_PRELOAD}"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
if (( $# == 0 )); then set -- python -m ehsbench.arena.benchmark; fi
if [[ ${1:-} == --lab ]]; then
    shift
    exec "${ISAACLAB_PATH:?Set ISAACLAB_PATH}/isaaclab.sh" -p "$root/ehsbench/arena/accelerator.py" "$@"
fi
exec "$@"
