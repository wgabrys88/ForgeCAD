"""Entry point. One graphics device, one field."""

import sys
from pathlib import Path

import gpu

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine


def device():
    gpu.init()
    name = gpu.platform.renderer_get()
    backend = gpu.platform.backend_type_get()
    print(f"GPU {name} backend {backend}", flush=True)
    if "NVIDIA" in name.upper():
        import nvidia
        return nvidia
    if "Iris" in name:
        import iris
        return iris
    raise RuntimeError(f"Unsupported graphics device {name}")


engine.main(device())
