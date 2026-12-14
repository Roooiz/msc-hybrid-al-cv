from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

DevicePreference = Literal["auto", "cpu", "cuda", "mps"]


@dataclass(frozen=True)
class DeviceInfo:
    """Результат проверки и выбора вычислительного устройства."""

    requested: DevicePreference
    resolved: Literal["cpu", "cuda", "mps"]
    torch_device: str
    is_available: bool
    torch_installed: bool
    cuda_available: bool
    mps_available: bool
    device_count: int
    device_name: str | None
    vram_total_mb: float | None
    torch_version: str | None
    cuda_version: str | None
    fallback_used: bool
    fallback_reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def probe_devices() -> dict[str, Any]:
    """Возвращает сводку по доступным вычислительным устройствам в текущем окружении."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        return {
            "torch_installed": False,
            "import_error": str(exc),
            "cuda_available": False,
            "mps_available": False,
            "device_count": 0,
            "devices": [],
            "torch_version": None,
            "cuda_version": None,
        }

    cuda_avail = bool(torch.cuda.is_available())
    mps_avail = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    count = int(torch.cuda.device_count()) if cuda_avail else 0

    devices: list[dict[str, Any]] = []
    for idx in range(count):
        props = torch.cuda.get_device_properties(idx)
        vram_mb = round(float(props.total_memory) / (1024.0 * 1024.0), 1)
        devices.append(
            {
                "index": idx,
                "torch_device": f"cuda:{idx}",
                "name": str(props.name),
                "vram_total_mb": vram_mb,
            }
        )

    return {
        "torch_installed": True,
        "import_error": None,
        "cuda_available": cuda_avail,
        "mps_available": mps_avail,
        "device_count": count,
        "devices": devices,
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda) if getattr(torch, "version", None) else None,
    }


def resolve_device(
    preference: DevicePreference = "auto",
    strict: bool = False,
    cuda_index: int = 0,
) -> DeviceInfo:
    """Проверяет доступность выбранного устройства и возвращает структурированную информацию.

    Если strict=True и запрошенное ускорение недоступно (например, нет GPU в контейнере
    или установлен CPU-сборка torch), выбрасывает RuntimeError.
    Если strict=False, безопасно откатывается на CPU (при наличии torch) с указанием причины.
    """
    pref: DevicePreference = preference.lower().strip()  # type: ignore[assignment]
    if pref not in {"auto", "cpu", "cuda", "mps"}:
        raise ValueError(f"Unsupported device preference: {preference}")

    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        if strict:
            raise RuntimeError(
                f"PyTorch is not installed in the current environment ({exc}). "
                "Install torch before running neural backends."
            ) from exc
        return DeviceInfo(
            requested=pref,
            resolved="cpu",
            torch_device="cpu",
            is_available=False,
            torch_installed=False,
            cuda_available=False,
            mps_available=False,
            device_count=0,
            device_name=None,
            vram_total_mb=None,
            torch_version=None,
            cuda_version=None,
            fallback_used=pref != "cpu",
            fallback_reason=f"PyTorch is not installed ({exc}); falling back to CPU.",
        )

    cuda_avail = bool(torch.cuda.is_available())
    mps_avail = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    count = int(torch.cuda.device_count()) if cuda_avail else 0
    torch_ver = str(torch.__version__)
    cuda_ver = str(torch.version.cuda) if getattr(torch, "version", None) else None

    def _cuda_info(idx: int, req: DevicePreference, fb_used: bool, fb_reason: str | None) -> DeviceInfo:
        safe_idx = max(0, min(idx, max(0, count - 1)))
        props = torch.cuda.get_device_properties(safe_idx)
        vram_mb = round(float(props.total_memory) / (1024.0 * 1024.0), 1)
        return DeviceInfo(
            requested=req,
            resolved="cuda",
            torch_device=f"cuda:{safe_idx}",
            is_available=True,
            torch_installed=True,
            cuda_available=cuda_avail,
            mps_available=mps_avail,
            device_count=count,
            device_name=str(props.name),
            vram_total_mb=vram_mb,
            torch_version=torch_ver,
            cuda_version=cuda_ver,
            fallback_used=fb_used,
            fallback_reason=fb_reason,
        )

    def _mps_info(req: DevicePreference, fb_used: bool, fb_reason: str | None) -> DeviceInfo:
        return DeviceInfo(
            requested=req,
            resolved="mps",
            torch_device="mps",
            is_available=True,
            torch_installed=True,
            cuda_available=cuda_avail,
            mps_available=mps_avail,
            device_count=count,
            device_name="Apple Silicon MPS",
            vram_total_mb=None,
            torch_version=torch_ver,
            cuda_version=cuda_ver,
            fallback_used=fb_used,
            fallback_reason=fb_reason,
        )

    def _cpu_info(req: DevicePreference, fb_used: bool, fb_reason: str | None) -> DeviceInfo:
        return DeviceInfo(
            requested=req,
            resolved="cpu",
            torch_device="cpu",
            is_available=True,
            torch_installed=True,
            cuda_available=cuda_avail,
            mps_available=mps_avail,
            device_count=count,
            device_name="CPU",
            vram_total_mb=None,
            torch_version=torch_ver,
            cuda_version=cuda_ver,
            fallback_used=fb_used,
            fallback_reason=fb_reason,
        )

    if pref == "cpu":
        return _cpu_info(req="cpu", fb_used=False, fb_reason=None)

    if pref == "cuda":
        if cuda_avail and count > 0:
            return _cuda_info(idx=cuda_index, req="cuda", fb_used=False, fb_reason=None)
        reason = (
            "CUDA is not available (no GPU passed through to container/VM "
            "or torch was built without CUDA support)."
        )
        if strict:
            raise RuntimeError(f"Strict CUDA requested, but unavailable: {reason}")
        return _cpu_info(req="cuda", fb_used=True, fallback_reason=reason)

    if pref == "mps":
        if mps_avail:
            return _mps_info(req="mps", fb_used=False, fb_reason=None)
        reason = "MPS backend is not available on this OS/hardware."
        if strict:
            raise RuntimeError(f"Strict MPS requested, but unavailable: {reason}")
        return _cpu_info(req="mps", fb_used=True, fallback_reason=reason)

    # pref == "auto"
    if cuda_avail and count > 0:
        return _cuda_info(idx=cuda_index, req="auto", fb_used=False, fb_reason=None)
    if mps_avail:
        return _mps_info(req="auto", fb_used=False, fb_reason=None)
    return _cpu_info(
        req="auto",
        fb_used=False,
        fb_reason="No GPU (CUDA/MPS) detected; selected CPU automatically.",
    )
