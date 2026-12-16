# Sourced by the container launchers. Retain shader and asset caches across
# --rm runs. Keep them on the same volume as the other EHSBench caches.
mkdir -p "$cache/runtime/"{kit,warp,cuda,assets,https}
runtime_mounts=(
    -v "$cache/runtime/kit:/isaac-sim/kit/cache"
    -v "$cache/runtime/warp:/root/.cache/warp"
    -v "$cache/runtime/cuda:/root/.nv/ComputeCache"
    -v "$cache/runtime/assets:/root/.cache/ov"
    -v "$cache/runtime/https:/tmp/https"
)
