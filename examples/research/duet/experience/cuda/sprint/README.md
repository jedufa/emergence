# Duet CUDA throughput experiment

**Status on 27 December 2026** — All four sm_75 builds linked. Cooperative
host replays agree with the independent reference in the windows below.
No GPU was available here. Device agreement, GPU timing and stability remain open.
This directory is an opt-in comparison based on `9630c297523735182785441be1776472a133b998`.
The original launcher, kernel, reporter, plans, historical results and source
identity remain intact. Use a separate checkout and an idle device.

## Run on the GPU

From the repository root on Linux, after the production service finishes,
choose a fresh output directory on an executable filesystem. Set CXX to
the compiler supported by the installed toolkit. On the rehearsal machine
that was GCC 13. The benchmark selects the device architecture via nvidia-smi.
Use Python 3.10+ and put nvcc on PATH or set CUDA_HOME.

```bash
CXX=g++-13 python3 -BS examples/research/duet/experience/cuda/sprint/bench.py \
    --out "$HOME/.local/share/emergence/duet-sprint-01" --width 4975 --k 32 --repeats 2
```

This runs in the foreground. Budget time for four builds, controls and eight
full batches. For an exploratory run use `--width 520 --repeats 1` in a
different directory. Small batches can underfill the GPU after extinctions.
For stronger timing evidence use four or more rounds. The other compiler
settings `--blocks 2` and `--blocks 4` request different launch bounds.
The default is 3. Evaluate each with identical inputs and a fresh directory.
To compile only, pass `--build-only sm_75 --out NEW_DIR`.

[bench.py](bench.py) uses the campaign's device selector, temperature checks,
batch timeout, row validator and timing convention. Each runner receives
identical ordered cases and K. The controls cross the 2400-tick rule with
odd tails at K=1 and reversed inputs at K=64. They include a repeated case
and differing challenge fields. Each executable must then reproduce **all
43 columns** of all 18 archived rows. Timed runs use the rehearsal key range,
full 57600 + 14400 horizons, and the 13 production conditions. The order of
executables reverses on alternate rounds. Any mismatch or allocation split
invalidates the comparison. Preserve failures and use a new directory on retry.

| Runner | CUDA transition | Development per batch |
| --- | --- | --- |
| baseline | Original production build | Every row |
| sharing | Original | Once per distinct seed, mode and prefix |
| kernel | Specialized | Every row |
| combined | Specialized | Once per distinct seed, mode and prefix |

Use `summary.json` for paired baseline seconds divided by candidate seconds.
The **kernel** ratio measures the benefit on equal work, including initialization,
reporting and batch validation. The **combined** ratio measures time saved
for the whole scientific result. These are elapsed batch times, with startup
included and compilation excluded. Per-run CSV, settings, binary hashes,
ptxas logs and samples stay alongside it. Local logs may contain paths or
device identifiers.

- `logical_tps` counts all recorded development and challenge steps, excluding
  extinct tails. It credits each result with its full shared history.
- `inferred_steps_per_second` uses each executed development once and adds
  every live challenge tick. The count follows the dispatch plan and verified
  rows. It is not a hardware performance counter. For the two unshared
  variants the counts must coincide.
- Report all rounds. Separate any time saved from doing fewer steps from
  changes in the cost of each step. Compare against the same-session baseline.
  The original 204,156 actual ticks/s was one different production batch.

## What changes the cost

[Prefix scheduling](prefix.cuh) keeps a dense group of distinct histories
at the front of the GPU buffers. Development uses seed and mode. The trajectory
also depends on its length. The challenge food key, row exchange and withdrawal
are dormant during development. A separate GPU launch copies the full native
row and overlay into disjoint destinations, restores each requested case,
then the original fork computes the entry digest and applies the intervention.
The frozen reporter checks the state and results return in input order.
Each batch stands alone, even if a family spans a batch boundary. If a
future experiment reads another field during development, extend the key
or disable sharing before use.

At full survival one complete origin costs 13 × 72,000 = 936,000 steps
independently and 3 × 57,600 + 13 × 14,400 = 360,000 with sharing. At
width 4,975 the first ordered batch has 1,149 distinct developments. For
the actual 18 [archive rows](../archive.json), summing dev_ticks gives
980,030, or 288,830 after grouping. Their 109,826 live challenge ticks
remain. This yields 1,089,856 versus 398,656 physical steps, 63.4% fewer.
Neither calculation includes copy time, reduced parallelism or launch cost.
With full survival, a tenfold reduction in total elapsed time still needs
about 3.85× greater throughput on the remaining work, ignoring fixed costs.

[The specialized transition](advance.cuh) uses a 256-thread block and
separate development and challenge instantiations. It keeps the original
environment, random addresses, effects, mate selection, native inheritance
and final census. The largest structural changes are as follows.

- Movement winners use 32-bit IDs. At most 256 births per tick and 72,000
  ticks keep the next ID below 18.5 million. Empty destinations are
  disjoint from all source sites, allowing both movement writes together.
- Each winning pair enters a compact list. A strict UID rank among winners
  removes dependence on atomic insertion order. Population counts and
  the 16 liveness words give the free slots in ascending order. This removes
  the serial 512-slot count per tick and the global scans per winner.
- Up to 32 development fee draws run in parallel. Each selected rank traces
  earlier pool swaps backwards. Larger bills retain the original shuffle.
- [Inheritance](births.cuh) distributes both strands over a warp, maps
  physical loci back to the original random draws and uses ballots to
  reconstruct markers and counts. Rare additions use the original placement.
- [Action selection](policy.cuh) packs seven memory adjustments into two
  integers. Six rows and weights bounded by six limit each deviation to 36.
  Centering at 64 avoids carry between positions. This logic assumes the
  fixed Duet inputs, masked tick feature and deterministic first maximum.
- Hidden updates use fixed triangular dependencies. Three site censuses
  are deferred to dispatch boundaries and extinction. No transition reads
  them between boundaries. The population and clock still advance each tick.

## Evidence before device execution

Compiled with CUDA 13.0.88, g++ 14.2.0, sm_75 and the original optimization
flags. The device used in production has a different compiler toolchain.
The baseline source ID is
`cbb9169a610988e2e3ff441fc9e91b7e8f8e092ec0eeb1cf0a655ed762860ad0`.

| Transition | Registers/thread | Shared bytes/block | Stack bytes | Spill stores / loads, bytes |
| --- | ---: | ---: | ---: | ---: |
| Original | 80 | 18,256 | 56 | 44 / 264 |
| Development | 80 | 12,008 | 0 | 0 / 0 |
| Challenge | 80 | 11,976 | 24 | 0 / 0 |

These are static assembler reports. They do not measure memory traffic,
occupancy or elapsed time. The compiler settings trade register pressure
against the number of blocks that can reside together.

A separate Linux analysis environment used [replay.cpp](replay.cpp) with
the original cooperative scheduler. All nine results matched
[checks.json](../checks.json), including shuffled lane scheduling, K from
1 through 64, early extinction, all five laws and all five interventions.
The adapter compares each dispatch's native state and persistent overlay
against the serial reference, omitting transient spoilage scratch. The long
prefixes use serial lead-in. Only their final 65 development ticks and the
short challenge run through the cooperative kernel. The ordered output
SHA-256 was `e7b5a033efecea522a954767c08c2f56391e6844e8ce679e6c1fcc99e3e78c50`.

A separate mixed batch used three distinct developments and nine requested
rows at K=32, including an extinct world, repeated rows, different challenge
fields, and every intervention. All nine output rows matched serial execution
in each order. The emulation exercises copying and scheduling, not GPU
memory ordering. To reproduce in an independent development environment
only, from the parent CUDA directory, use g++ with C++20 and glibc ucontext.

```bash
g++ -std=c++20 -O3 -fno-strict-aliasing -DDUET_REFERENCE -DDUET_LANES \
    sprint/replay.cpp reference.cpp -o "$work/replay"
g++ -std=c++20 -O3 -fno-strict-aliasing -DDUET_REFERENCE reference.cpp -o "$work/oracle"
```

Here `work` is an existing empty temporary directory. Invoke replay with
one index from 0 to 8, or feed the following lines to both
`"$work/replay" --batch` and `"$work/oracle"`. Compare stdout byte for byte
and repeat with the lines reversed. The two ordered SHA-256 values were
`0c80dd85fd19d627885329b22f3a138f098f85df1768431d92cb4ab2092cb6b2`
and `49022f4ba04081a9f638cfcaf360f272e1c11918914d722938e026bfe7b2c206`.

```text
3957669562 1 4 4 4019913137 2417 69
3950000034 0 0 0 3950000034 2417 69
3957669562 1 0 0 3957669562 2417 69
3957669562 2 3 3 4019913137 2417 69
3957669562 1 2 2 4019913137 2417 69
3950000034 0 2 4 3950000034 2417 69
3957669562 1 1 1 4019913137 2417 69
3957669562 2 0 4 4019913137 2417 69
3957669562 1 4 4 4019913137 2417 69
```
