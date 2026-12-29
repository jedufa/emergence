# What the vector4 archive supports

The [peer research tracks](../../../../docs/release/CPU_GPU_RESEARCH_TRACKS.md)
can each supply scientific evidence. The available records have different
levels of detail. The GPU profile keeps two sources separate.

| Input | Evidence available | Limit |
|---|---|---|
| [Control archive](../experience/cuda/archive.json) | Selected CPU reference rows used in vector4 engineering | 18 cases nested in four origins, chosen after seeing outcomes |
| [Promotion record](../experience/cuda/PROMOTION.md) | Reported device replay for the specified hardware and workload | The full returned device rows are unavailable to this adapter |

From the repository root, an offline caller can use the following functions.

```python
from examples.research.duet.eimf import gpu

report = gpu.build()
print(gpu.markdown(report))
```

`build()` uses the existing [Assist archive reader](../../../../tools/assist/investigate.py)
in offline mode. It checks row order, provenance, all 43 columns and the
independently available source values. Five native prefix digests would
require replay. No device replay, build, launch, grant or hardware status
check occurs here. The promotion report is pinned by digest and its counts
remain labelled as reported. Shared development can reduce executed ticks
relative to logical ticks. Neither quantity counts independent origins.

Of the CPU reference rows, one lost its population before challenge entry,
ten after entry, and seven retained living populations. The JSON profile
includes the cases per founder so the nine assignments of one founder do
not become nine replications. Outcomes here describe coverage only.

## What remains unassessed

The current population records cannot distinguish a subject updating its
own choices from turnover among individuals. A future adapter would require
versioned, approved per-choice evidence of identity, observations, scores,
winner, received consequences and costs, and matched branch histories.
Private-state claims additionally require state and reset/sham evidence.
Keep CPU observations separate and validate each supported GPU operation
before comparing routes. The reader has no permission to schedule work.
