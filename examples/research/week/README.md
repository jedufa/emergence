# A week of W32 experiments

Can selection make a transient warning useful to an agent that already gathers food? Read the [plan and decision rule](PLAN.md), [independent crossover protocol](CROSSOVER.md) and [CPU results](ACHIEVEMENTS.md) first. This is a development experiment with a supplied memory cell. It uses a separate build of W32. It does not change the default simulation.

## One start on the GPU host

Use this revision of the repository on Linux, with Python 3.10 or later, a C++20 g++, the NVIDIA driver and nvidia-smi, and a compatible CUDA toolkit including nvcc. Set CUDA_HOME if the toolkit is outside PATH and /usr/local/cuda. The campaign uses only the Python standard library. No Torch, pip install, elevated privileges or changes to clocks are required. Keep the computer powered, awake and ventilated.

From the repository root, run

```bash
python3 examples/research/week/campaign.py --detach
```

Wait for the startup verdict. It builds for the detected GPU, checks individual results against a serial reference, benchmarks batches, then runs in the background. The process does not install a service or survive a reboot. Repeat the command to resume. Outputs default to `~/.local/share/emergence/w32-week/`. The final `week_summary.zip` contains a report, comparison tables and selected run metadata. Keep the raw `chunks/` locally for reanalysis. No results are uploaded.

Other commands from the same directory

```bash
python3 examples/research/week/campaign.py --status
python3 examples/research/week/campaign.py --stop
```

Status includes whether the lock is active, completed cases, rate, projected cases, GPU samples and elapsed production seconds. A clean stop lets the active batch finish and summarizes completed results. Look at `campaign.log` and `status.json` for problems. A pause can require disk space, free VRAM or cooling. A parity mismatch or broken batch digest needs investigation before interpreting data. Never concatenate output roots. A changed source needs a different root. To rebuild the summary for a stopped run, use `python3 examples/research/week/analyze.py ~/.local/share/emergence/w32-week`.

## What runs

- One seed block has 16 matched worlds with the same initial conditions and local warning schedule. A cycle has 64 environments in a permuted order and takes 1,024 worlds. The unit of replication is one seed block. A million world runs correspond to 62,500 seed blocks across the panel.
- The panel varies risk duration (1, 2, 4 or 8 ticks), safe access (100, 60, 40, 30, 20 or 15 percent, or 60 or 40 percent followed by 15 percent) and general upkeep (none or one unit every 16 ticks). A zero fee removes the additional charge. Each world runs 2,500 ordinary ticks, 4,500 training ticks and 6,000 test ticks. Save the original measurement after 1,500 test ticks, then continue the same population without moving the cutoff. The later observation adds 4,500 ticks. Both snapshots retain the original schedule field of 6,000 for the length of training plus the initial test. Columns with the late_ prefix describe the continuation. This addition follows the CPU findings on the cost of the early deficit. The GPU panel explores different conditions.
- Controls include unrestricted behavior, timing, hunger, bias, supplied honest or unrelated warnings, rare modifiers and altered readout. The report separates erasing a response after the same training history from changing how evolution starts. Control 16 is the best of four simple policies selected with hindsight per seed. Control 17 picks by training births alone. Neither adds an experiment.
- The default budget is 168 cumulative production hours, up to 67,108,864 worlds. Setup and final analysis take extra time. Production includes cooling and verification. The last batch can overrun the budget. A million runs require about 1.65 completed worlds per second, or 21,495 world-ticks/s including overhead. Throughput is measured locally. Neither this rate nor continuous saturation is guaranteed.
- The launcher compares multiple widths up to 8,192 worlds per batch and 8 or 32 ticks per dispatch. It times the two leaders on longer calibration runs. Width is a batch size, not simultaneous residency. The selected width is constrained by reported free VRAM with a 768 MiB margin and a 512 KiB per-world allowance. Explicit allocation failure reduces the width and retries the same cases. No scientific output comes from tuning.
- The first production batch and roughly every 65,536 worlds get two full-length CPU spot checks. All batches have row, pairing and accounting checks. Completed CSVs use atomic publication with a digest in the filename. A stopped or interrupted run revalidates the contiguous committed prefix and continues at the first unpublished case. Evidence is not silently discarded.
- The launcher reserves 2 GiB of free disk plus batch space before launching. Allow roughly 0.3 to 0.5 GB per million worlds and more space for longer runs. It checks temperature before batches and during long calls. At a hot batch boundary (83 °C) it waits for 75 °C or cooler. An in-flight reading of 88 °C interrupts the batch. These are sampled software checks. Keep hardware protections active.

Use `--device 0` for a specific physical GPU, `--max-width 1024` to cap a batch, or `--hours 6` for a shorter cumulative budget. For a small first run, `--max-cases 1024` stops after one cycle. Omit the cap when resuming to extend it. Use the same `--root` outside the repository on every command if overriding the default. Keep the source unchanged for the duration.

## Developer reproduction

All commands here run from this directory. The CPU checks require g++ and Python. The replication, individual replay and extended analysis require NumPy. Use a fresh output directory for each new study.

```bash
python3 campaign.py --smoke-cpu
python3 campaign.py --build-only 75
g++ -std=c++20 -O3 -fno-strict-aliasing host_lanes.cpp reference.cpp -o /tmp/w32-lanes
/tmp/w32-lanes
python3 pilot.py /tmp/w32-pilot
python3 replicate.py /tmp/w32-replication
python3 focal.py /tmp/w32-replication
python3 extend.py /tmp/w32-replication
python3 confirm.py /tmp/w32-crossover
```

The build-only check requires nvcc. The optional cooperative host test uses Linux ucontext and exercises the optimized kernel without a physical GPU. Neither replaces the device checks. To score existing data, append `--score-only` to the replication, extended analysis or crossover commands. Keep 16-digit fingerprints as strings when reading CSVs.
