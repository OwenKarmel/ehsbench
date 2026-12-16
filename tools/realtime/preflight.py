"""Check the selected GPU, Arena runtime and compiled adapter before starting Kit."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(".cache/realtime"))
    parser.add_argument("--isaac", type=Path, default=Path("/isaac-sim"))
    parser.add_argument("--vr-gpus", nargs=2, metavar=("PHYSICS_PCI", "CAMERA_PCI"),
                        help="Verify the full PCI addresses of CUDA device zero and the selected EGL camera.")
    args = parser.parse_args()
    directory = args.directory.resolve()
    mode = os.environ.get("EHSBENCH_PHYSX", "accelerated")
    if mode not in {"accelerated", "stock"}:
        parser.error("Set EHSBENCH_PHYSX to accelerated or stock")
    if mode == "accelerated":
        from isaac_sim_accelerator.preflight import verify_build, verify_installation
        print(f"Verified {verify_installation(args.isaac)}", flush=True)

    import torch

    print(f"PyTorch {torch.__version__} requires a driver compatible with CUDA {torch.version.cuda}", flush=True)
    # Exercise an actual launch, including the image's CUDA libraries and driver.
    torch.zeros(1, device="cuda:0")
    torch.cuda.synchronize()
    props = torch.cuda.get_device_properties(0)
    print(f"CUDA device 0 is {props.name} (sm_{props.major}{props.minor}) at "
          f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}")
    if args.vr_gpus:
        from ehsbench.egl_devices import verify_pair
        print(verify_pair(props.uuid, *args.vr_gpus), flush=True)
    if mode == "stock":
        print("Using stock PhysX with Lab controls. The GPU kernel adapter is disabled.")
        return
    verify_build(directory, props)
    print(f"Loaded the adapter from {directory} with {shutil.disk_usage(directory).free / 2**30:.1f} GiB free")
    print("Run stock and accelerated trajectory checks before relying on a new GPU or runtime.")


if __name__ == "__main__":
    main()
