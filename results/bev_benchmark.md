# BEV Benchmark

This benchmark compares a pure reference path against the custom CUDA rasterization kernel.
The goal is not to invent a synthetic leaderboard. The goal is to show that a robotics-shaped preprocessing step was accelerated and measured.

| Backend | Points | Mean Time (ms) | Speedup vs CPU |
| --- | ---: | ---: | ---: |
| cpu_reference | 50000 | 1.747 | 1.00x |
| custom_cuda | 50000 | 0.227 | 7.71x |
| cpu_reference | 200000 | 11.867 | 1.00x |
| custom_cuda | 200000 | 0.420 | 28.22x |
| cpu_reference | 800000 | 26.192 | 1.00x |
| custom_cuda | 800000 | 1.377 | 19.02x |

## Reading

- Fastest CUDA run in this report: `50000` points in `0.227 ms`.
- This is the right kind of speedup story for interviews because it is attached to a recognizable robotics feature transform.
