"""Machine and dependency metadata used by the experiment CLI."""

import importlib.metadata
import platform
import shutil
import subprocess
import sys


def environment():
    info = {
        "python": sys.version,
        "platform": platform.platform(),
        "free_disk_gib": round(shutil.disk_usage(".").free / 2**30, 2),
        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
    }
    if shutil.which("nvidia-smi"):
        query = "name,driver_version,memory.total"
        result = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
            capture_output=True, text=True,
        )
        info["nvidia_smi"] = result.stdout.strip() or result.stderr.strip()
    return info


def cuda_smoke():
    import torch
    import torchvision

    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable in PyTorch {torch.__version__}")
    left = torch.ones((256, 256), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    product = left @ left.T
    torch.cuda.synchronize()
    if not torch.isfinite(product).all().item() or not (product == 256).all().item():
        raise RuntimeError("CUDA matrix multiplication returned unexpected values")
    return {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "capability": torch.cuda.get_device_capability(),
        "arches": torch.cuda.get_arch_list(),
        "bf16_supported": torch.cuda.is_bf16_supported(),
        "matmul_shape": list(product.shape),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
