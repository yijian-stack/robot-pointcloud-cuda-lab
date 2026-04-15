"""Compile the custom CUDA extension."""

from __future__ import annotations

from robot_pointcloud_cuda_lab import extension_available, load_extension


def main() -> None:
    if not extension_available():
        raise RuntimeError("CUDA is required to build this extension.")
    extension = load_extension(verbose=True)
    print(f"Loaded extension: {extension}")


if __name__ == "__main__":
    main()
