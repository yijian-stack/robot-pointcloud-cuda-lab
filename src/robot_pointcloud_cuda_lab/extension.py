"""Lazy loading for the custom CUDA extension."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import CUDA_HOME, load


def extension_available() -> bool:
    return torch.cuda.is_available() and CUDA_HOME is not None


@lru_cache(maxsize=1)
def load_extension(verbose: bool = False):
    if not extension_available():
        raise RuntimeError("CUDA extension requested but CUDA is not available on this machine.")

    root = Path(__file__).resolve().parents[2]
    build_dir = root / ".build"
    build_dir.mkdir(parents=True, exist_ok=True)

    if "TORCH_CUDA_ARCH_LIST" not in os.environ and torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"

    extra_cflags = ["/O2"] if os.name == "nt" else ["-O3"]
    extra_cuda_cflags = [
        "-O3",
        "--use_fast_math",
        "-lineinfo",
        "-allow-unsupported-compiler",
        "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH",
    ]

    return load(
        name="robot_pointcloud_cuda_ext",
        sources=[
            str(root / "csrc" / "pointcloud_ops.cpp"),
            str(root / "csrc" / "pointcloud_ops_kernel.cu"),
        ],
        build_directory=str(build_dir),
        extra_cflags=extra_cflags,
        extra_cuda_cflags=extra_cuda_cflags,
        verbose=verbose,
    )
