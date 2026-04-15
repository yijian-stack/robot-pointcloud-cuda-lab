# CUDA Learning Path

This repo is meant to teach CUDA through a robotics-shaped problem, not through abstract examples.

## Step 1

Read `src/robot_pointcloud_cuda_lab/reference.py`.

That file tells you what the kernel is mathematically doing:

- grid assignment
- per-cell count
- per-cell height sum
- per-cell squared-height sum
- per-cell max height

## Step 2

Read `csrc/pointcloud_ops_kernel.cu`.

Focus on:

- one thread processes one point
- the point is mapped to a grid cell
- atomics accumulate the per-cell statistics
- empty cells are handled in post-processing

## Step 3

Run:

```powershell
python scripts/build_extension.py
python scripts/run_bev_benchmark.py
```

This gives you a real benchmark result on your own GPU.

## Step 4

Run:

```powershell
python scripts/run_grasp_demo.py
```

This connects the CUDA output to a concrete robotics story:

- convert pointcloud to BEV statistics
- normalize height, density, and roughness
- select the best grasp cell

## Step 5

Modify one thing at a time:

1. change the block size in the CUDA kernel
2. change the grid resolution in `scripts/run_grasp_demo.py`
3. change the scoring weights in `src/robot_pointcloud_cuda_lab/grasp.py`
4. benchmark again and compare

## What to say in interviews

- I used a CPU reference path to validate correctness.
- I moved the expensive grid reduction into a custom CUDA kernel.
- I kept the output task-shaped for robotics instead of optimizing a meaningless primitive.
- I understand the next bottlenecks too: memory contention, atomics, and multi-feature fusion.
