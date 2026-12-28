# Duet GPU diagnostics

An opt-in engineering instrument for the GTX 1660 Ti and the frozen
27 December 2026 Duet runner. It uses only Python's standard library,
the existing CUDA build and row validators, and NVIDIA tools already
installed on the host. The original science runner and campaign are
unchanged. No CPU world simulation, driver installation, privilege
changes, clock changes, service manipulation or modification of the
production directory.

## Earlier diagnostic protocol

Install into an isolated worktree at the frozen launch revision
`9630c297523735182785441be1776472a133b998` with the sibling `sprint/`,
`stream/` and `diagnostics/` additions. Use GCC 13 and CUDA 12.4 on
the owner's machine. From the worktree root:

```bash
d=examples/research/duet/experience/cuda
export CXX=g++-13
run=$(mktemp -d "$HOME/.local/share/emergence/duet-diagnostic-XXXXXXXX")
nice -n 10 python3 -BS "$d/diagnostics/diagnose.py" observe \
    --out "$run/live" --seconds 120 --interval 2
```

Set `DUET_CAMPAIGN_ROOT` to the verified read-only production directory before using these commands, or supply `--campaign-root` explicitly. If multiple GPUs are
present, select the same physical GPU index with `--device`. The
observer creates no CUDA context and does not compile or simulate.
It samples temperature, memory use/free, GPU and memory activity,
clock rates, power and performance state where the driver exposes
them. It reads status and verifies up to three recent committed
receipt names, result hashes, row counts and tick totals. It reports
agent decisions per world-tick as a measure of active population and
the actual committed batch tick rates. Progress deltas across a short
window are coarse because a whole in-flight batch is invisible.

The next command is an **optional active probe** for an idle GPU. Wait for
the observer to report at least 2 GiB free and safe temperatures.
The script also checks directly before compilation and execution.

```bash
nice -n 10 python3 -BS "$d/diagnostics/diagnose.py" probe \
    --out "$run/contended"
```

This compiles baseline and all, using the GPU-only build, then executes
each exactly once on 128 rehearsal-range world requests of 128
development plus 32 challenge ticks, K=32. The baseline requests
about 61.3 MiB of explicit buffers. The streamed variant is limited to
128 MiB explicit. CUDA context and driver memory are additional. Each
child has a 15-second deadline. Sampling checks temperature and a 1
GiB free-memory floor during execution. On timeout or thermal/memory
stop only the diagnostic process group is terminated. Driver cleanup
may take extra time. CPU compilation can last longer and is launched
at reduced host priority. This may briefly slow the current GPU
campaign, especially a new allocation during the probe. No isolation
of GPU time is promised. Never loop the probe automatically or use
Nsight profiling against the live production process.

The short outputs must match byte for byte and pass existing row and
tick validation. These are **contended**, short, startup-sensitive
measurements. They can provide initial engineering evidence but cannot
establish an uncontended speedup. If the probe fails or is deferred,
keep the observer results and all logs.

## Once the card is free

The matrix and profile commands require an idle GPU. They check
campaign status, the user service, and compute process occupancy.
The checks are repeated before launches. If the campaign is still
active, defer these commands. On a machine without that systemd
service, pass `--service ''` (and the correct campaign path).

Start with a short fixed-horizon screen of all eight implementations.
This builds each once and checks original short controls (K=1 and
reversed K=64) plus all 18 historical results before measuring.
The baseline is always included. Every candidate must match its
ordered outputs, including every counter and both fingerprints.

```bash
nice -n 10 python3 -BS "$d/diagnostics/diagnose.py" matrix \
    --out "$run/screen" --variants baseline sprint stream cache alleles both weather all \
    --widths 2048 --ks 32 --budgets 768 --prefix 1024 --challenge 256 \
    --repeats 2 --minutes 30
```

Choose the best new runner from the six stream variants by paired wall
time (set `winner` below, e.g. weather). Repeat comparisons with the
baseline and sprint while changing width and K. The existing runner's
supported K range is 1–64; higher values need an engine change and
are not silently substituted. The default 30-minute timing budget
starts after compilation and controls. Each individual invocation has
a separate timeout. A completed comparison group needs both rounds.
If the budget expires, partial results remain and incomplete groups
are excluded from paired ratios.

```bash
winner=weather
nice -n 10 python3 -BS "$d/diagnostics/diagnose.py" matrix \
    --out "$run/width-k" --variants baseline sprint "$winner" \
    --widths 520 2048 4975 8192 --ks 8 16 32 64 --budgets 768 \
    --prefix 1024 --challenge 256 --repeats 2 --minutes 30
```

If free VRAM is inadequate for a wide baseline, stop before allocation
and preserve earlier results. Use the best feasible width and K for
the memory sweep. The cap applies to stream variants only.

```bash
nice -n 10 python3 -BS "$d/diagnostics/diagnose.py" matrix \
    --out "$run/budgets" --variants baseline sprint "$winner" \
    --widths 4975 --ks 32 --budgets 384 768 1536 2304 \
    --repeats 2 --minutes 20
```

For density comparisons, run separate short matrices with
`--workload survivor` and `--workload extinct` at width 520 and K=32.
These select distinct origins from the saved earlier panel where all
three modes reached the original fork or all three died, respectively.
They are strata based on historical lifetime, not a guarantee of
density at a different horizon. The actual density is calculated
from recorded decision counts and ticks. Mixed uses the rehearsal
seed range. Every configuration in a comparison uses the same cases.

Finally use production-length horizons (57,600 + 14,400) and a
selected width/K/cap for the winners. Allow sufficient time per child,
e.g. `--child-timeout 600 --minutes 45`. A full evidence-driven
benchmark may exceed the preliminary 30–60 minute screening estimate.
Do not declare a faster scientific engine from a short screen alone.

## Hardware profiling

Once idle, run this bounded profiling command.

```bash
nice -n 10 python3 -BS "$d/diagnostics/diagnose.py" profile \
    --out "$run/profile" --variants baseline sprint "$winner" \
    --widths 512 --child-timeout 120
```

The optional Nsight Compute CLI (`ncu`) is detected on PATH. The
script lists locally available sections and selects the applicable
SpeedOfLight, Occupancy, WarpStateStats, MemoryWorkloadAnalysis,
InstructionStats and SchedulerStats sections. It requests a single
matching kernel launch per phase, with the original clocks and no
forced cache flush. For the shared weather variant it also profiles
the separate draw-generation kernel. It saves the raw CSV and
`.ncu-rep` locally and parses available counter rows into the return
report. The unprofiled baseline provides the expected output. Profiled
invocations must still match it. Kernel replay can add overhead and
metric availability varies by GPU and installed tool version. The
profiler results are individual launches with different grid sizes.
Never use profiled elapsed time as campaign throughput.

If Nsight is missing, denied access to hardware counters or fails,
record the partial result and retain its logs. Do not use sudo or
change driver permissions. Ordinary timings, CUDA event durations for
stream variants, static ptxas resource evidence and device telemetry
remain useful. The nvidia-smi memory activity percentage measures
activity, not sustained achieved GB/s or SM occupancy.

NVIDIA reference documentation for CLI options and replay behavior:
https://docs.nvidia.com/nsight-compute/NsightComputeCli/
and https://docs.nvidia.com/nsight-compute/ProfilingGuide/.

## Evidence and interpretation

Each invocation creates a new directory and incrementally writes
`diagnostic.json` plus `diagnostic_return.zip` at the end or on a
handled failure. The ZIP contains the JSON report only. Raw logs,
source and compiler hashes, plans, complete output rows and
profiler reports remain in the local run directory. Send the JSON
ZIP to the analysis agent. It contains no production result rows,
seed lists or GPU UUID. Error strings may include local paths.
Inspect before sharing outside the owner/analysis workflow.

- For the live observer, compare committed tick rates, population
  density, GPU/memory activity, clock, thermal and memory evidence.
- For the matrix, rank paired total elapsed times at equal width,
  K, horizon, seed set and cap. The actual executed ticks/s and
  logical row-equivalent ticks/s are distinct. Shared prefix work is
  counted only once as physically executed steps. Reject mismatches.
- For the profile, examine memory throughput, integer instruction
  counts, active and eligible warps, stall reasons, occupancy,
  instruction counts and memory traffic using the metrics actually
  exposed. Compare launch dimensions and phase when interpreting.
- A full campaign comparison requires matching all 43 columns and
  sustained wall time. Report every round and any failures.

On the analysis host, `python3 -BS -m unittest -v test_diagnose`
from this directory checks the report and infrastructure with synthetic
telemetry and saved archive rows. It performs no CPU or GPU world
simulation. On 27 December 2026 all five infrastructure checks passed.
The subsequent device comparison is summarized in the
[final experiment](../final/README.md).

To send several completed or partial run reports in a single ZIP, pass
their exact directories. For example, after the live observation and
probe (only include directories which contain a diagnostic.json):

```bash
python3 -BS "$d/diagnostics/collect.py" --out "$run/RETURN_NOW.zip" \
    "$run/live" "$run/contended"
```

Later collect the screen, width/K, memory-cap and profile directories
the same way into a new ZIP. The collector stores an index and hashes
of the individual reports along with the JSON bytes.
