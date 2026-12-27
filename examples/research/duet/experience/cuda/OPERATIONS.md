# Operating a Duet GPU run

This is the controller for a **future** test on a Linux NVIDIA computer. No
production plan is selected. See the [single agent handoff](../../../../../GPU_AGENT.md) for the rehearsal and proposed study. The old W32 week campaign stays stopped and its
files are incompatible with this controller. Do not reuse its directory.

## Start, observe and resume

Use a fixed checkout and a durable local Linux filesystem that supports `flock`,
hard links, atomic directory rename and `fsync`. Keep the output outside the checkout.
Allow at least 2 GiB free in addition to the binaries, saved plan and results.
Use Python 3.10+ and the [native build prerequisites](README.md). The
worker uses `nvidia-smi` to select the first device in `CUDA_VISIBLE_DEVICES`,
or physical GPU 0 if no mask is set. Use physical indices or full GPU UUIDs
in the mask. MIG identifiers are unsupported. Choose `--device N` for a specific visible physical index.
The worker binds subprocesses to the selected UUID.

From the repository root, once a plan has been agreed and saved, use the
following command. Replace the placeholder filepath with that exact file.

```bash
c=examples/research/duet/experience/cuda/campaign.py
python3 -BS "$c" --plan /path/to/approved-plan.txt --detach
```

The command waits through compilation, GPU controls and timing before
announcing the worker PID. Omit `--detach` to stay in the foreground. The
worker exits when all assigned worlds are committed. A second worker cannot
acquire the same run lock. Different run directories do **not** coordinate GPU
use. Avoid starting other workloads on this GPU during the test.

The default directory is `~/.local/share/emergence/duet-cuda`. To use another
location, add the same `--root DIR` to **every** command, including monitoring.
These commands inspect the run, request a clean stop, and verify a stopped
run, respectively. They do not launch a simulation.

```bash
python3 -BS "$c" --status
python3 -BS "$c" --stop
python3 -BS "$c" --verify
```

`--stop`, Ctrl+C in the foreground and SIGTERM allow any current batch to finish
before exiting. During startup they can wait for the checks to finish. Use
`--status` to confirm `active` is false before verifying. The detached log is
`campaign.log` under the run directory.

**After reboot, repeat the start command.** The controller does not install a
boot service. The saved plan lets you omit `--plan` on restart. If supplied,
its bytes must match exactly. Repeat any nondefault device and width options.
All completed batches are checked before compiling anything. The first
unfinished batch runs again, with no attempt to restore individual agents or
GPU memory mid-world. Completed plans require no GPU on repeat invocation.
A detached worker can be terminated by an OS policy that ends user processes
at logout. Check `--status` after reconnecting.

## Reading progress and failures

`--status` prints one JSON object. `active` comes from the live lock. A stale
PID alone cannot keep a run active. An unlocked run last reported as running
or checking is shown as `interrupted`. `age_seconds` measures time since the
last status change. One long batch can legitimately keep that age rising.

- `completed`, `total`, `batches` and `in_flight` count complete worlds, assigned
  worlds, committed batches and worlds in the current batch, respectively.
- `world_ticks` counts actual development and challenge steps through survival
  or extinction. `world_ticks_per_second` divides these by cumulative validated
  batch time, excluding compilation, tuning, disk
  publication, restarts and failed work. `remaining_seconds` is a rough
  extrapolation from completed worlds. A stop or crash can leave `status.json`
  one publication behind. `--verify` reads the saved results directly.
- `last_batch` includes the most recent GPU sample for that batch, its actual
  calls. `width` and `k` during a run
  are the selected logical batch size and kernel step setting. Startup checks
  and calibration repetitions never count as completed worlds.
- On `failed`, inspect `error` and the indicated `work-*` directory. Keep
  `failure.txt` and any failed input, output, error stream or comparison rows.
  Resolve the error before restarting. A failed parity comparison requires
  investigation. A crash can also leave `work-*` and `.pending-*` directories.
  These are excluded from committed results. Leave them in place for diagnosis.

## Plan and safeguards

Each line has seven unsigned decimal integers in ASCII separated by whitespace.
There is no header. Empty lines, repeated cases and mixed horizons are refused.
Rows are independent invocations in file order. Reusing an origin across
conditions creates paired observations. It does not create independent
replicate origins. The controller checks syntax and ranges. Scientific
assignment, key overlap, controls and analysis remain separate design work.

| Field | Accepted values |
| --- | --- |
| `seed` | 32-bit unsigned origin key |
| `mode` | 0 blank, 1 copy, 2 fresh signs |
| `law` | 0 intact strand, 1 rare switches, 2 independent rows, 3 block, 4 inactive positions only, applied during the challenge |
| `intervention` | 0 intact, 1 withdraw all marked entries, 2 withdraw third physical row marks only, 3 withdraw marks outside that row, 4 replace the third reading with the second in scoring |
| `field` | 32-bit unsigned challenge food key |
| `prefix` | 1 to 57,600 development ticks, constant within the file |
| `ticks` | 1 to 14,400 challenge ticks, constant within the file |

Every launch checks fixed GPU controls against K=1 runs. It measures multiple widths
and kernel step settings, confirms two leading candidates on longer controls
when available, and records the choice. The default ceiling is 8,192 worlds,
limited by remaining cases and free VRAM with a 768 MiB reserve estimate. Use
`--max-width N` to lower it. Calibration speed does not establish sustained
throughput. Before accepting work, the selected K must also reproduce four
[full-length historical controls](archive.json) with real memory use and row
exchange. The launch record identifies these cases and their output digests.
The launcher never builds or runs a CPU simulator. Production has no replay
spot checks. Host work includes initialization, row accounting and disk I/O.
A CUDA allocation failure can subdivide a batch. All parts must pass together.
There is no production CPU fallback.

Before GPU work the launcher waits up to five minutes for a device at 83 °C or
above to cool to 75 °C. A sample at 88 °C or higher fails the run. Sampling
also occurs during long GPU calls at roughly ten-second intervals. The controller
makes no changes to clocks or power limits. Each GPU invocation has a one-hour
timeout and each production batch an overall two-hour
deadline. A timeout stops the run. A smaller width can be tried on restart if a
batch is too slow. The checkpoint interval is one whole batch, independent of
wall time.

## Evidence and recovery

- `inputs/` freezes the plan and an input manifest with source identity, plan
  SHA-256, checkout revision when available and creation time.
- `launch-<digest>.json` records the compiler log, GPU information,
  settings, comparison and timing history, and the first assigned index for that launch.
- `chunks/<zero-based-start>-<digest>/` contains `results.csv` with a header
  and a `receipt.json` binding its hash, row count, timing and telemetry to
  the launch. The worker flushes both files and their directory, publishes by
  directory rename, then flushes the parent. Read only published directories
  in numeric order. Each CSV has its own header.
- `--verify` and restart check the ordered prefix, launch and receipt digests,
  source, plan, exact assigned cases, row invariants and actual tick counts.
  Missing, duplicate or corrupted batches and a status ahead of saved data
  stop recovery. Keep the directory intact. Restore a known good backup or use
  a fresh run directory for changed sources or plans. Checksums detect damaged
  data. They cannot recover from disk loss. Back up the entire run directory.

To test the controller without hardware or an experiment, use the process
fault tests. They replace the backend in isolated child processes and temporary
directories. They cover kill and restart, interrupted publication, stale status,
changed inputs, missing or corrupted data, worker exclusion and clean pause.

```bash
python3 -BS examples/research/duet/experience/cuda/test_campaign.py -v
```
