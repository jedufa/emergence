# Six-row Duet on CUDA

**Default route for new supported Duet campaigns.** Use the [production launcher](production.py)
with the terrain-corrected `vector4` runner on compute capability 7.5. The
[operating guide](OPERATIONS.md) explains scope, rehearsal and resume. The
original [campaign launcher](campaign.py) and [benchmark](final/BENCH.md)
remain available with their frozen source identities.

A full replay on the GTX 1660 Ti returned 425,984 worlds over 87 batches with
identical reported output to the original campaign. Active batch time fell
from 28,311.07 s to 1,077.42 s (26.28×). The replay executed 1,477,819,047
physical ticks for 5,887,247,589 logical ticks. The production integration
must pass its own restart rehearsal before the first new study. See the
[promotion record](PROMOTION.md) for evidence and limits.

[Operating guide](OPERATIONS.md) · [Production launcher](production.py) ·
[CPU results](../INHERITANCE_STUDIES.md) · [Frozen cases](archive.json)

## Scope of the port

The question is whether unprepared populations can evolve useful memory of
their own balances, and what happens to it during reproduction. No survival
score, designated motor response, time cue or label for spoiled food is fed
to the added circuit. The two food streams and the change in risk are imposed.
The experiment therefore tests adaptation to a specific world.

| Component | Behavior | CPU source |
| --- | --- | --- |
| Founding | 32 × 32 sites, 256 agents, 512 slots, independent random native policies, energy 30, empty memory, masked tick feature | [opening](../opening/world.cpp) |
| Ecology | Symmetric jungle, simultaneous waste diffusion, two interleaved food streams, spoiled meals debit energy | [field](../growth/field.hpp), [flux](../../flux.hpp) |
| Reproduction | Minimum 60. Rest qualifies. Gathering also qualifies for the first 2,400 absolute ticks. Each parent supplies 15, newborn receives 30. | [gate](../opening/run.py), [family split](../level/study.hpp) |
| Memory | Two inherited strands, zero to six ordered units, gain 96, bound 1,023. A survivor records its actual ending balance. A newborn starts empty of experience. | [genome](../growth/genome.hpp) |
| Development | Risk 144/1,024. Structural increase and decrease proposals each 24/1,024 per strand, point proposals 8/1,024 per draw. Width determines the number of bills, charged to uniformly sampled living agents without replacement. | [cost](../upkeep/price.hpp), [growth](../duplication/world.cpp) |
| Growth modes | Blank, copy of eligible input and incoming signs, or independent signs at the same locations. No new motor connection at creation. Nonzero placements carry markers. | [marked spares](../duplication/spare.hpp) |
| Challenge | Risk 384/1,024. Both native and memory mutation stop. Reproduction continues. Each adult now pays its own probabilistic bill. Only the food field key may change independently of the origin. | [withdrawal](../duplication/withdrawal/README.md) |
| Transmission | Intact parental strands, rare switches, independent row switches, a shared block draw or an inactive-position control. Applied at challenge births only. | [packet rules](../linkage/rows.hpp) |
| Intervention | Intact, one withdrawal of all marked entries, only third-row marks, all marks except the third row, or substituting balance two for balance three in action scoring. | [removal](../duplication/withdrawal/follow.py), [reading](../growth/field.hpp) |

The two phases of a **world** use separate kernel launches. The short tail of
one dispatch can never push mutation past the planned boundary. A world stops
at extinction and remains in the output. The historical horizon is 57,600
development ticks followed by up to 14,400 challenge ticks. Shorter horizons
are useful for engineering. An early challenge can still overlap the
2,400-tick mating rule.

This supports the selected six-row experiments. It does not implement the
separate seven-step supplied-signal study, unrestricted network expansion,
the proposed residual copy encoding, event-by-event lineage tapes or every
conditional and matched intervention. Combining supported controls creates
new experimental conditions. Historical agreements cover the combinations
in the archive. They do not establish an advantage for copying or exchange.

## Implementation and integrity

Each world owns a 256-thread CUDA block, native W32 state and one
[overlay](overlay.hpp). The [original runner](runner.cu) keeps the entire batch on the
device across K-step calls and both phases. The promoted [vector4 runner](final/runner.cu)
shares identical development histories, reuses extinct slots and streams challenge windows. It stages up to 64 rows at a time
on the host. Explicit device buffers occupy at most 512 KiB per world, before
driver and kernel overhead. A single block processes each world independently.
The [fork](dispatch.hpp) fingerprints the state before any intervention.
Only surviving agents are subject to mark withdrawal. After a removal the
network is re-expressed and its state reconstructed from genuine readings.
The strict lower triangle forgets inputs older than its width, so six readings
suffice. Substitution changes a single decision's score input each tick and
leaves the recorded history intact.

The native [W32 kernel](../../../../../engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu)
uses the opt-in macro `EIEL_W32_DUET`. Standalone builds use the original
source directly. The shared optimized path also snapshots liveness before
deaths to keep concurrent clears away from reads of the same packed word.
No experiment-specific rules are enabled by default. The [serial adapter](reference.cpp)
uses the sequential transition, one tick per call. It corrects the native
energy feature after debiting fees. The parallel implementation scores first
and debits afterwards. Both apply the debit before effects and mate choice.

## Reproducing the checks without a GPU

Use little-endian x86-64 Linux, Python 3.10+, g++ with C++20 and glibc
`ucontext` for the cooperative tests. No Python packages, Torch or CMake are
required. From the repository root, use a temporary directory outside the
checkout on a filesystem that permits executing locally compiled binaries.

```bash
d=examples/research/duet/experience/cuda
python3 -BS "$d/verify.py" --jobs 9 --integration
```

The optional integration check needs 2 GiB free and can take several minutes.
It substitutes temporary test commands for the NVIDIA tools and uses
fixture rows. It never submits GPU work. For a compile-only CUDA check use
a compatible native toolkit and host compiler, with nvcc on PATH or CUDA_HOME
set. The architecture below is an example.

```bash
python3 -BS "$d/build.py" --build-only sm_89
```

The build discards its temporary files unless `--out` names a fresh directory.
Omit `--build-only` for a CPU-only build. To recover the two boundary frames
of an individual archived case, use a fresh path. This example replays a
historical control on CPU only.

```bash
work=$(mktemp -d)
python3 -BS "$d/build.py" --out "$work/bin"
echo '3957669562 1 0 2 3957669562 57600 14400' |
  "$work/bin/duet-cpu" --archive "$work/state"
sha256sum "$work/state.entry" "$work/state.end"
```

The files follow [the historical boundary format](../bias/replay.cpp).
They are for comparison and inspection. The controller resumes between
complete batches. It does not use these diagnostic frames as checkpoints.

## Reading the 43 result columns

The seven identifying columns are documented in [the plan format](OPERATIONS.md).
The [validator](backend.py) checks their order and ranges in every batch.

| Columns | Interpretation |
| --- | --- |
| `dev_ticks`, `dev_decisions`, `dev_births`, `dev_paid` | Actual development length, choices, births and energy debits |
| `growths`, `deletions`, `point_changes`, `up_attempts`, `down_attempts` | Memory edits and structural proposals before the freeze |
| `eligible`, `populated`, `placed`, `inherited`, `lost` | Eligible new rows, rows with placements, nonzero entries, transmitted entries retained or lost during development |
| `entry_active`, `width`, `deep`, `carriers`, `marks` | Pre-intervention population, total expressed width, count with structural depth at least three, marked agents and their marked entries |
| `removed` | Entries withdrawn once at the fork |
| `active`, `live_ticks`, `decisions`, `births`, `paid`, `altered` | Final population, actual challenge length, choices, births, energy debits and score vectors changed by substitution. A score change need not change the winning action. |
| `joint`, `packet_eligible`, `switched`, `changed`, `loci`, `copies`, `mosaics` | Challenge transmissions with at least three common rows, eligible rows, switched rows, rows with value changes, changed loci, changed strands and changed strands distinct from the alternative |
| `native_mutations` | Cumulative native count, checked to stay fixed throughout the challenge |
| `entry_hash`, `final_hash` | Fast 64-bit fingerprints of the native row and all agent slots, including marker state and inactive slots. Entry is striped, final is sequential. Compare like columns only. |

Fingerprints exclude study counters, scratch buffers and input metadata.
They aid comparisons. Separate SHA-256 digests protect the saved files.
A branch with no living agents still has a row. Include these failures in
the denominator when estimating emergence from random starts.
