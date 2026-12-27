# Follow the memory

* [The five retained changes](RESULTS.md) and [the other family](EARLIER.md)
  reconstruct the actual transmitted memory from life events.
* [Use in decisions](USE.md) covers connection cuts, calendar changes,
  matched choices and same-size action exchanges.
* [Replication and forecast](REPLICATION.md) separates the exploratory
  histories, the first repeat and a final prospective test. For a
  direct analysis of distinct implementations see [the formulas](../filters/RESULTS.md).

## One continuous run

Run from the repository root on little-endian Linux, with Python
3.10+ and g++ with C++20. No network, GPU, prebuilt native module
or Python package is needed. The scripts build disposable host
copies of the W32 research driver. State digests were recorded
on x86-64 Linux, GCC 14.2, Python 3.12.16.

```bash
o=examples/research/duet/experience/origin_link
python3 -BS "$o/replay.py"
```

To keep all recordings and reproduce the post-run family analyses,
use a **new** output directory. This is still one simulation, followed
by analysis, no forks. The second program checks every child with
a Python implementation of the inheritance rules. The third compares
the resulting tables against a separate native inheritance audit.

```bash
s=results/origin_link
python3 -BS "$o/replay.py" --out "$s"
python3 -BS "$o/all_births.py" "$s/raw" "$s/all"
python3 -BS "$o/native_check.py" "$s/raw" "$s/all"
python3 -BS "$o/earlier.py" "$s/raw" "$s/earlier/res"
```

The original serial simulation is deterministic on this tested setup.
The starting point is the designed S2400 research initialization.
It does not load the final state of a prior study or reproduce the
project's historical engine under all its old settings. The tapes
are evidence for reconstruction, not arbitrary restart checkpoints.

## Multi-world experiments

These are separate, potentially lengthy jobs. Retain the output from
the one-world command above and generate the [fresh random-founder
panel](../opening/README.md) at the location below. Use the same
shell from the repository root. Do not mix a partial output with a
new run. The compiled probes check their patch sites before building.

```bash
p=results/opening/fresh/panel.csv
python3 -BS "$o/run.py" "$s/stress"
python3 -BS "$o/triangle.py" "$s/triangle"
python3 -BS "$o/analyze.py" "$s" "$s/raw" "$s/stats"
python3 -BS "$o/history.py" "$s/raw" "$s/history"
python3 -BS "$o/cohort.py" "$p" "$s/raw" "$s/cohort" --jobs 2
python3 -BS "$o/other.py" "$s/other" --panel "$p" --cases "$s/cohort/cases"
python3 -BS "$o/allocate.py" "$p" "$s/assignment"
python3 -BS "$o/persistence.py" "$p" "$s/assignment" "$s/calendar"
python3 -BS "$o/motors.py" "$p" "$s/cohort/cases" "$s/motors"
python3 -BS "$o/validation.py" "$s/validation" --jobs 3
python3 -BS "$o/behavior.py" "$p" "$s/behavior"
python3 -BS "$o/behavior.py" "$s/validation/panel.csv" "$s/behavior_new" --new
python3 -BS "$o/swap.py" "$s"
python3 -BS "$o/forecast.py" "$s/forecast" --jobs 4
python3 -BS "$o/../filters/analyze.py" results/filters
```

## Evidence layout

The portable archive uses the same subdirectories beneath `data`.
It compresses the two raw tapes as zlib streams in `origin_link/raw`.
The four text records for this same case are in
`opening/fresh/shared/solo`. The top-level verifier restores them
in a temporary directory, checks hashes, rebuilds summary tables
from the actual episode rows, validates ledgers and reproduces all
three periods of comparator presence. The archive stores no executable
binary.

`source` denotes development through step 57,600, `hard` the intact
challenge, and `third` a substitution branch. In the motor-mask study
`third` denotes the selected output subset. End census zero means
extinct. In the matched-assignment bins, size zero holds the totals.
`before` and `after` are signed intakes on the current group, not
adjacent dates. `numerator` divided by bin size contributes the exact
uniform-assignment expectation. Blank per-gather entries mean no
eligible gathers. Swap mode 0 measures two alternatives on intact
proposals, 1 applies the same-sign exchange and 2 the cross-sign
exchange. Positive differences favor keeping the sign.
