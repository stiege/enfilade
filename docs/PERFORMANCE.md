# Where the time goes

A large run spends most of its time on two things: working out what each point
can see, on the processor, and estimating the measures, on the GPU. In December
2026 we profiled a run over all of Singapore (20.2M cells, 16.6B edges, at 5 m
with a 150 m radius and 3 steps) and fixed what stood out, one thing at a time.
It went from 855 to 469 seconds, and every fix left the results identical to the
last bit.

These charts are of the CUDA method, on a laptop with an RTX 3080 Ti, in the
engine that became Enfilade. The download uses the portable GPU method instead,
which is slower: the same run took 18 minutes on an M4 Pro MacBook Pro.

![Time for each stage of the run, after each fix](images/profiling-fixes.png)

| Fix | What the profile showed |
|---|---|
| Parallel grid | One thread was testing every point against every obstacle |
| Index built during GPU work | The processor sat idle while the GPU worked, then built the output file's index |
| Pinned, double-buffered upload | The GPU waited for each batch of the graph to arrive |
| Neighbour bitmap | Sorting each point's neighbours, which marking them on a bitmap puts in order anyway |
| Reused crop buffer | Allocating memory again for every point |

Enfilade has all of these but the second, dropped to keep the code simple.

## Keeping the GPU busy

The graph is 34 GB, more than the GPU's memory, so every step sends it over in
batches. This is 1.5 seconds of that, before and after the upload fix:

![GPU activity before and after the upload fix](images/profiling-gpu-timeline.png)

Before, sending (blue) and computing (green) took turns, and the GPU was busy 70%
of the time. Now one batch is sent while the GPU works on another, and it's busy
all the time. What's left (red) is the GPU fetching its own counters, which don't
fit in its memory either at this size.

## How we measured

- [Parca](https://www.parca.dev) sampled the processor and timed each GPU kernel
  over the whole run, with no measurable slowdown.
- [Nsight Systems](https://developer.nvidia.com/nsight-systems) recorded the GPU
  timeline, for 25 seconds of the second step.
- After each fix, a full run was compared with the first one, cell by cell in
  every column.

To see how long your own run will take, use *Estimate size and run time* in QGIS,
or `sh enfilade estimate`.
