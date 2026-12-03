"""Helpers shared by all worker processes.

Each pipeline stage (STT, translation, TTS) runs as its own short-lived process.
When the process exits, every byte of VRAM it held goes back to the GPU, so we
never rely on empty_cache() to free memory between models.
"""
from __future__ import annotations

import json
import logging
import os
import site
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def setup_logging(name: str) -> logging.Logger:
    logging.basicConfig(
        level=os.environ.get("VOXFLOW_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        stream=sys.stderr,
    )
    return logging.getLogger(name)


def enable_system_certs() -> None:
    """Use the Windows certificate store for HTTPS.

    This machine rejects the default bundled CA list (TLS inspection), so model
    downloads fail without this.
    """
    try:
        import truststore

        truststore.inject_into_ssl()
    except ImportError:
        pass


def add_nvidia_dll_dirs() -> list[str]:
    """Expose the DLLs from NVIDIA's pip wheels (cuBLAS, cuDNN) on Windows.

    CTranslate2 loads them by name, so their folders must be on the DLL search
    path before it is imported.
    """
    added: list[str] = []
    if os.name != "nt":
        return added
    for sp in site.getsitepackages():
        nvidia = Path(sp) / "nvidia"
        if not nvidia.is_dir():
            continue
        for bin_dir in nvidia.glob("*/bin"):
            os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ["PATH"]
            added.append(str(bin_dir))
    return added


def gpu_snapshot() -> dict | None:
    """VRAM usage of GPU 0 via NVML (sees all processes, not just this one)."""
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        name = pynvml.nvmlDeviceGetName(h)
        pynvml.nvmlShutdown()
        return {
            "name": name if isinstance(name, str) else name.decode(),
            "total_mb": mem.total // 2**20,
            "used_mb": mem.used // 2**20,
            "free_mb": mem.free // 2**20,
        }
    except Exception:
        return None


def log_vram(log: logging.Logger, label: str) -> None:
    snap = gpu_snapshot()
    if snap:
        log.info("VRAM %s: used %d / %d MB", label, snap["used_mb"], snap["total_mb"])


def write_json(path: Path, data: dict) -> None:
    """Atomic write. On Windows the final rename fails while another process
    (e.g. the web server polling status.json) has the file open, so retry briefly."""
    import time

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    for attempt in range(50):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.05)


def is_cuda_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda_error_out_of_memory" in msg
