# CPU cost of D4

One serial worker with GCC 14.2, C++20 and O3. Three repeats on a shared
host. [Fixed inputs](bench_sites.csv) isolate 2,457,600 native site updates
with stock cycling through 0–63 and 614,400 quality queries on founding
positions per configuration per repeat. Timing includes setup of each
stock and summation. The [opening experiment](bench_world.csv) instead
allows populations to diverge. Do not infer speed from their lifetimes.

| Enabled | Median CPU ns per update | Median CPU ns per quality query |
| --- | ---: | ---: |
| None | 29.87 | 40.89 |
| Renewal | 30.54 | 41.06 |
| Persistent quality | 29.81 | 13.69 |
| Both | 30.60 | 12.88 |
| Both and seasons | 34.02 | 18.54 |

Persistent quality uses one counter draw instead of two. Across the eight
configurations the median ratio of median CPU time with the additional
observer to the historical observer was 1.036, ranging from 0.961 to
1.116. Opening runs covered 39,594 ticks and 4,387,692 decisions. The
historical and D4 observers agreed on all checked native states and counts.
Only baseline reached 2,400 ticks on this one fixture.

The native row stays at 265,472 bytes. The ecological configuration is
12 bytes, with no additional per-site state. The CPU observer uses 16,736
additional bytes including scratch, of which 12,632 are persistent.
D4 adds a 24-byte checkpoint header. Diagnostics can remain outside the
hot GPU state. No CUDA performance or equivalence claim follows.

Build `benchmark.cpp` via [build.py](../../build.py), run with argument
`sites` and again without arguments. Transformed source list digest
`34729b5951e3c60883ccb506e700ae7be4b2c8d0aa3edc0298e9be344a2a5053`.
