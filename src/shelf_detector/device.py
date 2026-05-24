from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DeviceInfo:
    cuda_available: bool
    cuda_device_count: int
    mps_available: bool


def resolve_device(device: str, *, device_info: DeviceInfo | None = None) -> int | str:
    info = device_info or detect_device_info()
    stripped = device.strip()
    normalized = stripped.lower()

    if normalized == "auto":
        if info.cuda_available and info.cuda_device_count > 0:
            return 0
        if info.mps_available:
            return "mps"
        return "cpu"

    if normalized == "cpu":
        return "cpu"
    if normalized == "mps":
        if not info.mps_available:
            raise ValueError("device=mps requested, but PyTorch MPS is not available")
        return "mps"

    if stripped.isdigit():
        device_index = int(stripped)
        if info.cuda_available and device_index < info.cuda_device_count:
            return device_index
        if device_index == 0 and info.mps_available:
            return "mps"
        if device_index == 0:
            return "cpu"
        raise ValueError(f"device={stripped} requested, but only {info.cuda_device_count} CUDA device(s) are available")
    return stripped


def detect_device_info() -> DeviceInfo:
    try:
        import torch
    except ImportError:
        return DeviceInfo(cuda_available=False, cuda_device_count=0, mps_available=False)

    cuda_available = bool(torch.cuda.is_available())
    cuda_device_count = int(torch.cuda.device_count()) if cuda_available else 0
    mps_backend = getattr(torch.backends, "mps", None)
    mps_available = bool(mps_backend is not None and mps_backend.is_available())
    return DeviceInfo(cuda_available=cuda_available, cuda_device_count=cuda_device_count, mps_available=mps_available)
