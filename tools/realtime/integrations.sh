# Optional sibling checkouts. Baseline runs need neither package.
integration_mounts=()
accel="${ISAAC_ACCELERATOR_ROOT:-$root/../isaac-sim-accelerator}"
cameras="${ISAAC_CAMERAS_ROOT:-$root/../isaac-camera-streams}"
if [[ -d "$accel/isaac_sim_accelerator" ]]; then
    integration_mounts+=(-v "$(realpath "$accel"):/work/isaac-sim-accelerator:ro")
fi
if [[ -d "$cameras/isaac_camera_streams" ]]; then
    integration_mounts+=(-v "$(realpath "$cameras"):/work/isaac-camera-streams:ro")
fi
