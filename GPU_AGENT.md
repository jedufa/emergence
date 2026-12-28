# Current GPU operator instructions

See the [research roadmap](ROADMAP.md#start-here) for the goal, GPU
milestones and evidence requirements. Separate elapsed ancestry depth
from aggregate throughput. The roadmap grants no launch authority.

CPU and GPU are peer research tracks under the [shared scientific lifecycle](docs/release/CPU_GPU_RESEARCH_TRACKS.md). This guide governs GPU execution only; CPU research continues independently.

For new supported W32 Duet campaigns, the production route is
[vector4](examples/research/duet/experience/cuda/PROMOTION.md).
Follow that record and the updated
[operating guide](examples/research/duet/experience/cuda/OPERATIONS.md).
Run the production launcher rehearsal on an idle GPU before launching a
new scientific plan. The historical handoff below remains the reference
for its original source and existing campaign roots.

---

# GPU operator handoff · Emergence · 27 December 2026

**Run the rehearsal first. Report the result and stop there until the owner
chooses the long run.** The previous warning campaign stays stopped. Its run
directory and launcher are separate. Use the branch
`codex/emergence-engine-repairs-20261227` of `jedufa/emergence`.
[3703513](https://github.com/jedufa/emergence/commit/3703513431b3d1438f976f2b01e220dc7a3e222c)
contains the GPU-only changes. This file is the operator's complete brief.

## One command for the rehearsal

Use an idle Linux NVIDIA machine, a fixed checkout and a durable local
filesystem outside the repository. From the repository root run

```bash
python3 -BS examples/research/duet/experience/cuda/mission.py dry
```

This command runs in the foreground. Keep the terminal alive or use tmux.
It uses the first visible NVIDIA GPU. Add `--device N` to choose a physical
nvidia-smi index. Use a single visible GPU or a full GPU UUID when there is
any ambiguity. The command allocates its own directory under
`~/.local/share/emergence/duet-rehearsal`. Override with `--root DIR` on
every invocation if necessary. Keep at least 2 GiB free beyond the data.
Use a filesystem supporting flock, fsync, hard links and atomic rename.

**No CPU simulations.** All world ticks and timing controls run on CUDA.
The host compiles, initializes rows, dispatches batches, reads counters,
compares saved fingerprints and commits files. No CPU oracle is built or
run by dry or production launch. Do not invoke verify.py, archive_test.py,
genes_test.cpp, host_lanes.cpp, a CPU build or a CPU fallback on this PC.
`campaign.py --verify` just audits saved records. Save questionable rows for
later independent replay elsewhere.

## Before launch

Use Python 3.10+, g++ with C++20 and a compatible nvcc, driver and
nvidia-smi. The launcher builds on demand. No Python packages or Torch are
required. Do not change clocks, fan curves or power limits. Prevent system
sleep using the owner's usual settings. Do not update the checkout while
running. Record the following output with the local run notes. Redact personal
paths and device identifiers before publishing any logs.

```bash
git status --short --branch
git rev-parse HEAD
python3 --version
g++ --version
nvcc --version
nvidia-smi
df -h "$HOME"
```

Respect local changes. If necessary use a separate worktree of the requested
revision. CUDA_HOME may point at the toolkit when nvcc is outside PATH.

## What success looks like

The run is deliberately bounded. The wrapper gives the commands a combined
one-hour budget per invocation. Fast completion is fine. It does not busy-wait
to fill an hour. It has no authority to start the long campaign.

1. Compile the native runner for the device. Run short GPU controls at K=1
   and check repeated results across launch settings. K is the number of
   ticks per kernel call. Select width and K using observed time. Match four
   full-depth GPU trajectories against frozen historical records.
2. Run one batch of at most 128 worlds and deliberately pause. Verify the
   saved prefix. Start a fresh worker, repeat startup checks and finish the
   remainder. The two workers exercise a process restart without a reboot.
3. Verify all **512** records, including **18** exact historical rows and
   **38 × 13** pilot rows. Check matching entry fingerprints within each
   origin and growth mode. Repeat the completed launch and require no change.
   The final JSON must report `dry_run` equal to `PASS`, `completed` equal to
   512 and `historical_matches` equal to 18. Expect at least two batches.

An interrupted rehearsal can resume with the same command. A repeat on a
complete directory verifies old work. For a fresh hardware test use a new
root. A timeout is a failed timing attempt even if a later resume completes.
Keep the original logs and total elapsed time across attempts. No rehearsal
row belongs in the scientific sample.

## Monitoring and repair

From a second terminal at the repository root use

```bash
d=examples/research/duet/experience/cuda
dry="$HOME/.local/share/emergence/duet-rehearsal/run"
python3 -BS "$d/campaign.py" --root "$dry" --status
nvidia-smi
```

The status JSON reports the live lock, phase, complete and in-flight worlds,
actual world ticks, recent GPU sample, batch rate, rough time remaining and
age of the report. It updates at batch boundaries. A long batch can have
an old report. Check the process and GPU before diagnosing a stall. To
interrupt the **dry wrapper** use Ctrl+C in its terminal. The wrapper owns
the deliberate restart, so a pause request to its first child alone does
not stop the wrapper. After it exits, audit with

```bash
python3 -BS "$d/campaign.py" --root "$dry" --verify
```

- **Build or device failure.** Inspect the error, toolkit location, g++
  compatibility, GPU visibility and driver. Look in the indicated work
  directory for compile.log and failure.txt. A compiler-only diagnostic is
  `python3 -BS "$d/build.py" --build-only sm_89`, replacing sm_89 with the
  actual target. No GPU is exercised by this diagnostic.
- **Allocation failure.** The launcher subdivides on CUDA allocation failure
  only. If needed, resume with a smaller `--max-width`. Check free VRAM and
  competing processes. Do not lower scientific horizons or change seeds.
- **Heat or hang.** The launcher waits for cooling at 83 °C, aims for 75 °C
  and aborts on a sample at 88 °C. These are software thresholds, not a
  guarantee. Inspect hardware and logs before retrying. Timeout or Ctrl+C
  can leave uncommitted work. Retain it and the terminal output.
- **Wrong results.** Preserve mismatch.csv, failed input and streams when
  present, launch and receipt files, plan, commit, compiler and driver.
  Identify the first differing case and column. Reproduce on GPU alone at
  K=1 and at the failing K using the saved input and same executable. Do not
  regenerate expected results to make the check pass. Escalate unresolved
  discrepancies for later independent analysis.
- **Storage, source or plan mismatch.** Stop, preserve the directory and
  verify the original revision and plan. Never edit a receipt, delete a
  published chunk or advance a cursor by hand. Record repairs in separate
  commits. A code change requires a fresh root and a new rehearsal.

Report the exact revision and source ID, GPU and driver, wall time including
startup, verified rows, actual ticks, committed batches, width, K, measured
batch throughput, temperatures, free disk and any interruptions. Published
results are in `run/chunks/<start>-<digest>/results.csv` with a header per
chunk. Launch files record timing trials and binary hashes. Preserve the
entire run locally. A short mixed panel cannot establish peak throughput,
power-loss durability or five-day stability.

## Proposed experiment · Does copying help memory arise or only become necessary later?

**Forecast.** Exact copying may leave survival from random beginnings close
to random-sign growth, while some surviving populations come to depend on
the copied inputs. The earlier discovery population lost all 16 challenges
after third-row removal. It was selected after observing a large effect.
The new test asks how often that dependence appears from fresh starts.
A second question is whether exchanging memory rows during reproduction
disrupts the adaptations that survive.

Each origin has a new food field shared across 13 worlds. The 32 × 32
ecology, unprepared native policies, empty initial memory, energy costs,
mutation probabilities and opening mating rule stay fixed. Develop for
57,600 ticks. Then raise risk, switch food key and stop both mutation
systems for up to 14,400 further ticks. Reproduction continues. No rule
rewards memory, complexity or a particular choice.

| Challenge from the same development history | Blank growth | Copy incoming signs | Fresh signs at matching positions |
| --- | --- | --- | --- |
| Intact, whole strands | yes | yes | yes |
| Intact, independent row exchange | yes | yes | yes |
| Second balance supplied in place of third | yes | yes | yes |
| Remove all remaining marked entries once | — | yes | yes |
| Remove only third-row marked entries once | — | yes | yes |

Blank growth has no marked entries. A physical third row and a third-oldest
reading are different interventions. Fresh signs control for adding nonzero
wiring. Row exchange tests transmission during challenge only. This design
does not measure evolution of a recombination strategy.

### Decisions to freeze before launch

Use the origin as the independent unit. Retain every early extinction as
zero survival in all affected branches. Require equal entry hashes and
development counters among forks within each origin and mode. Never pool
13 rows as 13 independent starts. Analyze all planned origins, including
failures. Missing rows mean unfinished work. Reserve the following four
two-sided paired tests as one Holm family at 0.05.

1. **Copy specificity.** Compare intact survival under copying versus
   random signs. This isolates the direction of the new inputs.
2. **Net benefit.** Compare intact survival under copying versus blank
   growth. A gain over blank alone could come from adding wiring.
3. **Reliance.** Within copying compare intact survival against one-time
   third-row withdrawal. Count rescues as well as losses. Report how many
   starts actually had marks to remove.
4. **Transmission.** Within copying compare intact whole-strand survival
   against independent row exchange. Report changed loci and mosaics so a
   weak manipulation is visible.

Use exact paired binomial tests on discordant pairs, two-sided, with p=1 for
zero discordances. Report each 2 × 2 table, survival difference in percentage
points, raw and adjusted p-values, and 95% paired bootstrap intervals over
origins using 10,000 resamples with seed 27122026. Run analysis after collection
elsewhere. Do not claim equality from a nonsignificant difference.

Secondary outcomes include the fraction surviving intact but lost under
third-reading substitution, the reverse fraction, all-mark versus third-row
losses, and the difference in withdrawal effects between copy and random
signs. Examine whether exchange harms copy more than blank. Also compare
entry rate, depth, width, survival time including extinction, actual debits
per decision and births. Deep structure by itself does not prove memory use.
If dependence repeats, retain all discordant keys for later tracing. Freeze
a separate fresh-field replication before retesting selected histories.
Do not promote selected replays to population evidence.

### Sizing and launch after approval

Choose exactly one origin count before inspecting scientific outcomes. For a
five-day budget reserve one day for uncertainty. A conservative initial
estimate uses the measured actual ticks per second times 345,600 seconds,
divided by 936,000 maximum ticks per origin. Round down to a supported size.
If the estimate falls below the smallest size, discuss the budget first.
The rehearsal is small and extinction mix affects speed. No throughput is
assumed. Never extend the sample because the result is almost significant.

| Origins | Worlds | Maximum world ticks |
| ---: | ---: | ---: |
| 4,096 | 53,248 | 3,833,856,000 |
| 8,192 | 106,496 | 7,667,712,000 |
| 16,384 | 212,992 | 15,335,424,000 |
| 32,768 | 425,984 | 30,670,848,000 |
| 65,536 | 851,968 | 61,341,696,000 |

The deterministic schedule uses distinct origin and field ranges starting
at 2,538,000,000 and 2,638,000,000. Rehearsal keys are separate. The generator
was checked through 65,536 starts for duplicate and overlapping keys. A scan
of tracked research files found no literal keys in these ranges at the
starting revision. This cannot exclude unrecorded private experiments.
Record N, rationale, plan SHA-256, source ID and test definitions in the
local run notes before starting. Use the following only after the owner
approves the long campaign and N. The shell requires an explicit N.

```bash
d=examples/research/duet/experience/cuda
base="$HOME/.local/share/emergence/duet-inheritance"
mkdir -p "$base"
python3 -BS "$d/mission.py" plan --origins "${N:?set approved origin count}" --out "$base/plan.txt" &&
python3 -BS "$d/campaign.py" --root "$base/run" --plan "$base/plan.txt" --detach
```

After startup no agent is needed. Use the following commands separately
for status, clean stop after the current batch, audit while stopped and
restart after reboot. Use the same checkout and root throughout.

```bash
python3 -BS "$d/campaign.py" --root "$base/run" --status
python3 -BS "$d/campaign.py" --root "$base/run" --stop
python3 -BS "$d/campaign.py" --root "$base/run" --verify
python3 -BS "$d/campaign.py" --root "$base/run" --detach
```

The launcher times widths up to 8,192 worlds and chooses K on the device.
It saves each verified batch by atomic rename and fsync. A reboot requires
relaunch. Only the unfinished batch needs rerunning on intact storage.
Production has a one-hour GPU-call limit and two-hour logical batch limit.
Neither is a reboot service or a guarantee of progress. Monitor free space,
back up results and preserve failures. Keep source fixed until the final audit.
