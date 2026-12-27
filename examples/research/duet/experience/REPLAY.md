# Replaying the internal memory experiments

Use a normal development checkout on Linux. For the archived experiments
we used g++ 14.2 with C++20 and assertions, Python 3.12.16 and NumPy
2.3.5. The project's installed test environment uses Python 3.14.11.
No GPU is needed. The [log](LOG.md) links each frozen protocol and
corresponding results. Some internal names repeat in parent directories.
Use the programs in this directory and its subdirectories.

## Small replay from the repository root

```bash
python3 examples/research/duet/experience/demo.py
```

This needs only Python's standard library and g++. Change the example with
`--origin 0` through `--origin 95`. The default origin illustrates a
late improvement among sources that originally used eligibility 31.
It replays the acquisition and duration experiments and verifies all 80
records for the chosen origin. It does not simulate the other studies.

## Recalculate results from the evidence package

If the separate internal memory ZIP is available, extract it to a new
directory. From its root, the following verifies SHA-256 digests and
recalculates estimates from the recorded observations.

```bash
export OPENBLAS_NUM_THREADS=1
python3 -B source/examples/research/duet/experience/verify_memory.py .
```

This uses NumPy. It leaves the raw data alone. It verifies all replay
fingerprints, the compact reader, key uniqueness and zero-time accounting,
and regenerates the contrast tables, ancestry summaries and the
intervention tables. This is a rescore. It does not rerun every world.
Repeat with the documented NumPy version if exact floating-point
formatting differs.

The separate `WORLD_READER.html` reads the 96 strict transfer histories
offline. To regenerate it from a checkout and that evidence folder, set
`evidence` to the extracted folder and use a new output file.

```bash
p=examples/research/duet/experience
python3 "$p/independent/viewer.py" "$evidence/data/independent/fresh.csv" reader.html
```

## Regenerate key simulations from the repository root

Use a fresh output location. The full panels are CPU intensive. A strict
transfer and the continuous experiment use separate seeds. The threshold
and silent controls must use the exact strict transfer panel.

```bash
set -eu
out=$(mktemp -d)
echo "$out"
p=examples/research/duet/experience
jobs=3
python3 "$p/independent/study.py" "$out/fresh.csv" --jobs "$jobs" > "$out/effects.csv"
python3 "$p/independent/audit.py" "$out/fresh.csv" "$out/effects.csv" > "$out/summary.csv"
python3 "$p/memory/unbroken.py" "$out/unbroken.csv" --jobs "$jobs" > "$out/unbroken-effects.csv"
python3 "$p/independent/signals.py" "$out/fresh.csv" "$out/unbroken.csv" > "$out/signals.csv"
python3 "$p/selection/merit.py" "$out/merit.csv" --independent "$out/fresh.csv" --jobs "$jobs" > "$out/merit-effects.csv"
python3 "$p/memory/threshold.py" "$out/threshold.csv" --independent "$out/fresh.csv" --jobs "$jobs" > "$out/threshold-effects.csv"
```

The other single-reading studies have their exact schedules and controls
in the linked plans. To run them one at a time in the same shell, use
new paths. This set includes a new version of establish.py inside memory.

```bash
for run in acquire flexible inplace establish edge
do
  python3 "$p/memory/$run.py" "$out/$run.csv" --jobs "$jobs" > "$out/$run-effects.csv"
done
python3 "$p/memory/duration.py" "$out/duration.csv" --acquire "$out/acquire.csv" --jobs "$jobs" > "$out/duration-effects.csv"
python3 "$p/contest/spread.py" "$out/spread.csv" --acquire "$out/acquire.csv" --jobs "$jobs" > "$out/spread-effects.csv"
python3 "$p/selection/selection.py" "$out/selection.csv" --jobs "$jobs" > "$out/selection-effects.csv"
python3 "$p/selection/replay.py" "$out/selection.csv" "$out/replay.csv" --jobs "$jobs"
```

Use [anatomy](memory/ANATOMY.md) on flexible.csv, [physical ancestry](origin/RESULTS.md)
on acquire.csv, and the original [moderate results](MODERATE.md) for
[erosion](erosion/REPRODUCE.md) followed by [rescue](rescue/REPRODUCE.md).
The [coarse sensor](internal/RESULTS.md) and [founding](founding/RESULTS.md)
studies have their own drivers. Match the exact revision in [the log](LOG.md)
to audit a historical run. Avoid digest substitutions or using pilot data
as a replacement for a missing cohort.
