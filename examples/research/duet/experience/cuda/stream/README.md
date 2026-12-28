# Duet CUDA experiment 2 · Bounded memory and shared site draws

**27 December 2026.** This is an isolated experiment for the W32 Duet launch
at `9630c297523735182785441be1776472a133b998`. The first experiment in
[../sprint](../sprint/README.md) is unchanged. The production runner, scientific
cases, saved campaign and recovery service remain separate. Only a hardware
comparison can establish actual performance. All times produced by the
benchmark must come from the selected GPU machine.

## First test on a free card

Use a separate checkout with both sibling folders under
`examples/research/duet/experience/cuda/`. Run from the repository root on
Linux with Python 3.10+, nvcc and a compatible host compiler. On the rehearsal
PC use CUDA 12.4 and GCC 13. Choose a new directory each time. The launcher
uses the current device selector, UUID, temperature cutoffs and timeout. It
rejects an active compute process on the selected card. Wait for the campaign
to finish and check its service separately before starting.

```bash
CXX=g++-13 python3 -BS examples/research/duet/experience/cuda/stream/bench.py \
    --out "$HOME/.local/share/emergence/duet-stream-01" \
    --width 4975 --k 32 --repeats 2 --budget-mib 768 \
    --variants baseline sprint stream cache alleles both weather all
```

This full comparison runs eight builds, short controls, 18 archived cases
per executable and 16 full-width batches. If time is tight, the default
four runners are baseline, sprint, stream and weather. Each label selects a
distinct executable. The label `all` selects just the combined experiment.
For a first small test, use width 520 with one repeat. For a compile-only
check, pass `--build-only sm_75`. Keep CPU replays off the campaign PC.

| Name | What runs |
| --- | --- |
| baseline | Frozen launch runner, each row independent |
| sprint | First combined kernel and shared development |
| stream | Sprint transition with device initialization and the bounded pool |
| cache | Stream plus the on-chip controller cache |
| alleles | Stream plus transposed inheritance data |
| both | Cache and alleles together on stream |
| weather | Stream plus shared site draws |
| all | Cache, alleles and shared site draws on stream |

**Second test.** Compare the strongest new runner with sprint at several
pool sizes. Replace `weather` below with the winner. The reference runs once
per round. Each selected stream runner runs once per cap per round.

```bash
CXX=g++-13 python3 -BS examples/research/duet/experience/cuda/stream/bench.py \
    --out "$HOME/.local/share/emergence/duet-stream-02" \
    --width 4975 --k 32 --repeats 2 --variants sprint weather \
    --sweep-mib 384 768 1536 2304
```

If results are close, repeat the finalists in a fresh directory with four
rounds. Test width 8192 separately to examine a larger queue at fixed memory.
A narrow pool can create more waves or smaller grids. A large pool can sit
partly unused. Prefer the lowest elapsed time that reproduces every row.
Never count a failed batch or silently retry at a different width.

## What to measure

The first timed label supplies the reference. For each configuration, the
benchmark runs controls at K=1 and reversed inputs at K=64, checks all 43
columns of every archived row, then compares every timed CSV byte for byte.
The control cases include an extinction, a repeated request, differing
challenge fields, the tick-2400 boundary and all five laws and interventions.
Large caps that fit the same small controls share that check. The timed
panel uses rehearsal seeds, the 13 production conditions and full horizons
of 57,600 + 14,400 ticks. Runs alternate forward and reverse order.

- Inspect `summary.json` for paired wall-time ratios, medians, device memory
  samples and temperature. `rounds.json` preserves individual observations.
  Wall time includes preflight sampling, startup, transfers, reporting and
  validation, excluding builds and writing the evidence. Cooling waits can
  affect it. `batch.json` records process seconds separately.
- `logical_tps` credits the full history to each requested output.
  `executed_tps` counts shared development once per distinct seed, mode and
  prefix, then adds every live challenge tick. The baseline executes all
  histories. These counts come from validated rows. A separate device-header
  tally must agree for each stream runner.
- For stream runners, CUDA events time the transition spans including any
  generation of shared site draws. They exclude compaction, index uploads,
  layout conversion, initialization, reporting and host verification. These
  times can include idle gaps between launches. Use `median_transition_tps`
  to diagnose costs and paired wall time to select a runner.
- `peak_explicit_bytes` covers the requested device buffers. The ABI gives
  the two earlier runners' sizes. Stream also checks its own allocations
  against free memory and the cap. Sampled whole-device MiB include the
  driver and other clients. The 500 ms sampler can miss short peaks.
  The cap applies only to the six new variants.
- Each stream invocation writes `stream.json` with physical slots, roots,
  waves, challenge windows, extinct families, readbacks, swaps, launches,
  grid blocks, seed-ticks, allocation and event timing. The per-run folder
  also contains its inputs, CSV, checked counts and timed samples. Retain
  source and binary hashes, compiler logs and all failed attempts locally.

## Where the memory goes

The original runner requests 265,472 bytes of native state, 236,592 bytes
of study data and 4 bytes of counters for each world. That is about 0.479
MiB. Its tuner limits candidate width using the number of free MiB after a
768 MiB reserve, effectively budgeting 1 MiB per world. The 2,465 MiB
whole-device reading is consistent with the 2,382 MiB of direct requests
at width 4,975. Device activity, memory occupancy and memory bandwidth
measure different things.

The new runner initializes each development from its own seed on the GPU.
Each physical slot uses 502,300 bytes including control and movement
buffers. By default the runner requests at most 768 MiB and separately
keeps 768 MiB of free space after allocations. It checks free memory after
context creation and again after allocation. These are point-in-time checks.
CUDA context, allocator granularity, driver overhead and display use are
outside the explicit cap.

| Ordered requests | Distinct developments | Launch MiB | Stream MiB / slots | Shared draws MiB / slots | Root waves with shared draws |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 520 | 120 | 248.98 | 306.58 / 640 | 309.08 / 640 | 1 |
| 4,975 | 1,149 | 2,382.08 | 767.89 / 1,603 | 767.88 / 1,553 | 1 |
| 8,192 | 1,891 | 3,922.41 | 767.89 / 1,603 | 767.58 / 1,520 | 2 |

These are allocation calculations at K=32 with sufficient free memory.
For a small batch, keeping an immutable source plus the challenge copies
can require more space. At 4,975 the reduction in explicit buffers is 67.8%.

The scheduler reserves room for challenge copies. It checks extinction at
the first K boundary reaching 1,024, 2,048, 4,096 and subsequent powers of
two, and at phase end. Only a small header summary travels to the host.
Disjoint pairs swap dead slots below the new cutoff with live slots above
it. No second world pool is needed. The GPU forks each extinct development
once and the frozen reporter verifies the result. Its siblings cannot enter
a challenge. They receive the same verified outcome and their own seven
input fields. Live developments stay immutable while surviving branches
run in balanced windows using the available slots. Output order is restored.

## Three independent changes to the kernel

1. **Shared environmental draws.** For the frozen Duet configuration the
   native RNG depends on seed, world UID 1, absolute tick and site. The
   1,024 sites consume 6 carrying bits, 2 growth bits, 1 activation predicate
   and 3 jungle bits apiece. A preparatory kernel generates the original
   counter draw once per distinct live seed, step and site in the current
   window, and stores the 12 useful bits in 16 bits. Each world applies its
   own state. Challenge spoilage, controller decisions, mutation, mating
   and inheritance keep their own rules. A header check verifies the seed,
   UID and absolute time before any active world uses the packet. The map
   is rebuilt after compaction and at every new phase or window. At K=32
   each distinct seed takes 64 KiB, plus an 8-byte index per physical slot.
   The 383 seeds at width 4,975 use 23.94 MiB for draws inside the pool.
   Extra launches and traffic can outweigh fewer random-number calculations.
2. **Controller cache.** Four shared 32-bit words per agent hold six signed
   11-bit hidden values, the 21 ternary sense and link weights, width and
   decision deltas. One thread owns a slot throughout a dispatch. Birth
   resets controller state and preserves the slot's counters. A flush
   restores canonical state, including inactive slots, before the final
   census. The 8 KiB per block can reduce the number of resident blocks.
3. **Inheritance layout.** A separate kernel transposes raw alleles in
   place using 16 KiB of shared scratch. A warp now reads adjacent loci
   for one parent together. The original layout separates those reads by
   512 bytes. Inherited weights are assembled in registers. The inverse
   transform runs before the fork or final fingerprint. This costs two
   transforms per phase. Neither this variant nor the cache needs another
   global buffer.

## Evidence available before hardware timing

Run `python3 -BS examples/research/duet/experience/cuda/stream/work.py`
to reproduce the allocation table and a projection from the earlier
[512-origin panel](../duplication/data/panel.csv). That study had three
follow-ups per mode, yielding 4,608 rows. Of 1,536 developments, 384 reached
the challenge. The model uses recorded lifetimes, K=32 and the same pool
cuts. The current 13-condition workload can have different survival.

| Historical work projection | Baseline | Sprint | Stream | Weather |
| --- | ---: | ---: | ---: | ---: |
| Executed world steps | 71,358,980 | 24,984,058 | 24,984,058 | 24,984,058 |
| Transition grid blocks | 10,368,000 | 4,838,400 | 809,808 | 809,808 |
| Full terminal state reads | 4,608 | 4,608 | 2,304 | 2,304 |
| Site RNG calls in transitions | 73,071,595,520 | 25,583,675,392 | 25,583,675,392 | 8,774,615,040 |

The extra weather kernel generates 8,568,960 seed-ticks, including unused
tails up to each check. This removes 65.7% of the site RNG calls versus
stream. Retired blocks formerly did a cheap early return. The grid-block
counts exclude helper kernels. None of these ratios measures a speedup.

Compiled for sm_75 with CUDA 13.0.88, g++ 14.2.0 and three blocks as the
launch-bounds target. The specialized transitions all used 80 registers
and reported zero spill loads and stores. Shared bytes per block were
12,008 / 11,976 for development / challenge, or 20,200 / 20,168 with the
controller cache. The launch kernel used 18,256 bytes with 44 / 264 bytes
of spill stores / loads. CUDA 12.4 can make different compiler decisions.

A separate Linux analysis host ran the nine existing cooperative replays
for cache, alleles, both, weather and all. Each of the 45 results matched
the saved rows. Each set of nine produced SHA-256
`e7b5a033efecea522a954767c08c2f56391e6844e8ce679e6c1fcc99e3e78c50`.
The adapter checks persistent state at dispatch boundaries. Long histories
use serial lead-in and cooperative execution for the last 65 development
steps and 69 challenge steps. A temporary host adapter also exercised the
combined pool with four nine-case plans. All 36 outputs matched the serial
oracle including at forced small capacities.
Host adapters cannot validate CUDA memory ordering, device performance or
the installed toolchain on the GTX 1660 Ti.

For independent development replay on another Linux machine only, use
the sprint README's cooperative build command with `stream/replay.cpp`
and the relevant defines `-DSTREAM_CACHE`, `-DSTREAM_ALLELES` and
`-DSTREAM_WEATHER`. Invoke indices 0 through 8 in order and compare
against [checks.json](../checks.json). No CPU test is part of the GPU handoff.
