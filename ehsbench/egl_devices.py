"""Select the graphics device independently of the CUDA ordinal used by Isaac Lab."""

from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
import uuid


def _pci_addresses(root=Path("/proc/driver/nvidia/gpus")):
    result = {}
    for path in root.glob("*/information"):
        for line in path.read_text().splitlines():
            label, _, value = line.partition(":")
            if label.strip() == "GPU UUID":
                result[value.strip().lower()] = path.parent.name.lower()
    return result


def cuda_uuid_at(pci):
    """Resolve the CUDA mask for the RTX worker before importing Kit."""
    addresses = _pci_addresses()
    names = [name for name, address in addresses.items() if address == pci.lower()]
    if len(names) != 1:
        raise ValueError(f"Expected one NVIDIA GPU at {pci}. Available PCI addresses: {sorted(addresses.values())}")
    return "GPU-" + names[0].removeprefix("gpu-")


def devices():
    """Return (EGL index, GPU UUID, PCI address) for NVIDIA devices advertising persistent IDs."""
    from mujoco.egl import egl_ext as egl

    # EGL_EXT_device_persistent_id identifies the device even when CUDA and
    # EGL enumerate the two cards in different orders.
    binary = egl.eglGetProcAddress(b"eglQueryDeviceBinaryEXT")
    string = egl.eglGetProcAddress(b"eglQueryDeviceStringEXT")
    if not (binary and string):
        return []
    query = ct.CFUNCTYPE(ct.c_uint, ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p, ct.POINTER(ct.c_int))(binary)
    extensions = ct.CFUNCTYPE(ct.c_char_p, ct.c_void_p, ct.c_int)(string)
    pci = _pci_addresses()
    found = []
    for index, device in enumerate(egl.eglQueryDevicesEXT()):
        supported = (extensions(device, 0x3055) or b"").split()  # EGL_EXTENSIONS
        if b"EGL_EXT_device_persistent_id" not in supported or b"EGL_NV_device_cuda" not in supported:
            continue
        raw = (ct.c_ubyte * 16)()
        size = ct.c_int()
        if query(device, 0x335C, len(raw), raw, ct.byref(size)) and size.value == len(raw):  # EGL_DEVICE_UUID_EXT
            name = "GPU-" + str(uuid.UUID(bytes=bytes(raw)))
            found.append((index, name, pci.get(name.lower(), "")))
    return found


def select(request, available):
    """Accept an EGL ordinal, an NVIDIA GPU UUID or a full PCI address."""
    value = str(request).strip().lower()
    if value.isdecimal():
        return int(value)
    matches = [i for i, name, pci in available if value and value in {name.lower(), pci.lower()}]
    if len(matches) != 1:
        raise ValueError(f"Could not uniquely identify camera GPU {request!r} in {available}")
    return matches[0]


def configure():
    """Run only in the worker, before creation of the EGL context."""
    requested = os.environ.get("EHSBENCH_RENDER_GPU")
    if requested is None:
        return ""
    available = devices()
    index = select(requested, available)
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(index)
    location = next((pci or name for i, name, pci in available if i == index), "")
    return f" (EGL {index}{', ' + location if location else ''})"


def _current_index():
    """Query the device behind the actual current EGL display."""
    from mujoco.egl import egl_ext as egl

    address = egl.eglGetProcAddress(b"eglQueryDisplayAttribEXT")
    display = egl.eglGetCurrentDisplay()
    if not address or not display:
        return None
    query = ct.CFUNCTYPE(ct.c_uint, ct.c_void_p, ct.c_int, ct.POINTER(ct.c_void_p))(address)
    handle = ct.c_void_p()
    if not query(display, 0x322C, ct.byref(handle)):  # EGL_DEVICE_EXT
        return None
    for index, device in enumerate(egl.eglQueryDevicesEXT()):
        if ct.cast(device, ct.c_void_p).value == handle.value:
            return index
    return None


def display_device(selected):
    """Two identical cards have indistinguishable GL_RENDERER strings."""
    index = _current_index()
    if index is None:
        return selected + " (EGL display unverified)"
    expected = os.environ.get("MUJOCO_EGL_DEVICE_ID")
    if expected is not None and int(expected) != index:
        raise RuntimeError(f"Camera context opened on EGL {index}, requested EGL {expected}")
    location = next((pci or name for i, name, pci in devices() if i == index), "")
    return f" (active EGL {index}{', ' + location if location else ''})"


def verify_pair(cuda_uuid, physics_pci, camera_pci):
    """Preflight only. Verify the CUDA card and a real off-screen GL context.

    Resolve both addresses independently. CUDA device zero can be a masked
    ordinal and the EGL list can include unrelated adapters.
    """
    by_id = _pci_addresses()
    device = "gpu-" + str(cuda_uuid).lower().removeprefix("gpu-")
    actual = by_id.get(device)
    if actual != physics_pci.lower():
        raise RuntimeError(f"CUDA device 0 at {actual or 'unknown'}, expected {physics_pci}")
    if camera_pci.lower() not in by_id.values():
        raise RuntimeError(f"No NVIDIA GPU at {camera_pci}. Available PCI addresses: {sorted(by_id.values())}")
    os.environ.update(PYOPENGL_PLATFORM="egl", MUJOCO_GL="egl", EHSBENCH_RENDER_GPU=camera_pci)
    configure()
    from mujoco.egl import GLContext

    context = GLContext(16, 16)
    try:
        context.make_current()
        index = _current_index()
        address = next((pci for i, _, pci in devices() if i == index), "")
        if address != camera_pci.lower():
            raise RuntimeError(f"Current EGL display at {address or 'unknown'}, expected {camera_pci}")
        return f"Verified CUDA device 0 at {actual} and active EGL {index} at {address}"
    finally:
        context.free()


if __name__ == "__main__":
    for i, name, pci in devices():
        print(f"EGL {i}  {pci}  {name}")
