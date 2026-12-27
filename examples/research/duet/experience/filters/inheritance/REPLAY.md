# Verify the inheritance experiments

Start at the **repository root** on this branch. Python 3.10+ and its
standard library suffice for the first command. All other modes compile
at least the small-edit search. Use little-endian Linux, C++20 g++
with `-ftrivial-auto-var-init=pattern`, and an executable temporary
directory with space for a disposable source tree. The reference host
used x86-64, Python 3.12.16 and GCC 14.2.0. No GPU is involved.

## Check the records in Git

```bash
d=examples/research/duet/experience/filters/inheritance
python3 -BS "$d/verify.py"
```

[The launcher](verify.py) runs [unit tests](test_inheritance.py),
checks static screen coverage and inheritance counts, and rebuilds summaries
that have retained observation tables. It checks the original edits,
dose and other origins, both restoration panels, coordinate comparisons
and choice witnesses, the [failed observer](coordinates/failure.py),
the detour, unedited histories, mutation split and rare-carrier studies.
It recomputes the separate paired tests for [first birth](FIRST_BIRTH.md),
[confirmation](CONFIRM.md) and [point streams](STREAMS.md), including
ties, field ordering, distinct new field sets and the zero-mask control.

It also links four recording receipts to their panels. For child 171459
the actual inherited and newborn sequences in the unedited receipt must
give the strand hashes and wiring in both dose receipts. Compact checks
cannot recover unrecorded states or validate a digest against absent
bytes. They run no simulation.

## Recreate the selected histories from tick zero

```bash
python3 -BS "$d/verify.py" --replay
```

This adds the [original-field IR recording](check/README.md),
[both partial introductions](ancestry/README.md), and the [first
unedited success](history/README.md). Each starts at development,
checks the opening and source hashes, and audits actual transmissions
against the keyed draws. The regenerated source at tick 57,600 also
drives the [small-edit search](small/README.md) and [named encoding
screen](SCREEN.md). Both must reproduce the archived CSVs byte for byte.
The launcher discards temporary recordings.

To retain the four recordings, use a fresh directory outside the checkout.
The final line checks those recordings and reruns the two screens without
simulating again. Use `--source "$t/history/source"` instead of
`--recordings "$t"` to add just the screens to the compact checks.

```bash
t=/absolute/path/to/new-recordings
mkdir "$t"
python3 -BS "$d/check/verify.py" --out "$t/check"
python3 -BS "$d/ancestry/verify.py" --out "$t/ancestry" --jobs 1
python3 -BS "$d/history/replay.py" --out "$t/history"
python3 -BS "$d/verify.py" --recordings "$t"
```

## Compare to the earlier evidence archive

The [handoff inventory](../../HANDOFF_FILES.md) links to the ZIP in
the project owner's Library. Its source predates this study. Check
the [release hash](../../OPPORTUNITY_RELEASE.md), extract to a fresh
directory, then give the current launcher its **data** directory.

```bash
zip=/absolute/path/to/Emergence_How_Memory_Evolved_Evidence.zip
dest=/absolute/path/to/new-extraction
hash=7c47363cf5582cbcd1fad9ca413b385c9d9ca0204c43a3d0b8829e0116b66393
printf '%s  %s\n' "$hash" "$zip" | sha256sum -c - &&
    mkdir "$dest" &&
    python3 -BS -m zipfile -e "$zip" "$dest" &&
    python3 -BS "$d/verify.py" --archive "$dest/data"
```

This adds hash checks for the 16 earlier main panels, compares new keys
to 2,296 historical keys, checks development and nine intact challenges
against the earlier joint study, and reproduces the [entry census](transport.csv)
and [other edit lists](data/other_edits.csv). The screens use the archived
`origin_link/forecast/snapshots/4082144908.source.z`. Combining
`--archive` with a replay or supplied source runs the screens once on
that source. These are targeted comparisons. See the release record for
verification of the full prior archive.

## Rebuild the population panels through STREAMS

This longer, serial run retains raw files. Choose a separate new output
directory with ample free space. Simulations regenerate their populations
from zero and consume the committed plans, edit lists, selections and
control records. External archive access is optional. Several later
experiments deliberately reuse earlier fields or selected successes.
The stored results include extinction, failed predictions and technical
controls. Results across fields from the same development are conditional
on that population. Repeating the same keyed birth gives no additional
independent origins.

```bash
set -eu
d=examples/research/duet/experience/filters/inheritance
o=/absolute/path/to/new-panels
mkdir "$o"
python3 -BS "$d/run.py" "$o/data" --jobs 1
python3 -BS "$d/analyze.py" "$o/data" --save
python3 -BS "$d/verify.py" --source "$o/data/0/source"
python3 -BS "$d/run.py" "$o/alt" --alt --jobs 1
for table in development windows traces
do
    cmp "$o/alt/$table.csv" "$o/data/$table.csv"
done
for panel in dose other
do
    python3 -BS "$d/followup.py" "$panel" "$o/$panel" --generate --jobs 1
done
python3 -BS "$d/exception.py" "$o/raw-exception" --jobs 1
python3 -BS "$d/post.py" "$o/exception" --raw "$o/raw-exception"
python3 -BS "$d/exception.py" "$o/raw-shadow" --shadow --jobs 1
python3 -BS "$d/post.py" "$o/shadow" --raw "$o/raw-shadow" --shadow --prior "$o/exception"
python3 -BS "$d/coordinates/panel.py" "$o/coordinates" --jobs 1
python3 -BS "$d/coordinates/revisit.py" --root "$o/coordinates" --out "$o/coordinates/choices.csv"
python3 -BS "$d/detour.py" "$o/detour" --run --raw "$o/raw-detour" --jobs 1
for panel in unedited split
do
    python3 -BS "$d/$panel.py" "$o/data/$panel.csv" --run --raw "$o/raw-$panel" --jobs 1
done
python3 -BS "$d/rare.py" "$o/rare" --run --raw "$o/raw-rare" --jobs 1
python3 -BS "$d/first_birth.py" "$o/birth" --run --raw "$o/raw-birth" --jobs 1
for panel in confirm streams
do
    python3 -BS "$d/$panel.py" "$o/$panel" --run --raw "$o/raw-$panel" --jobs 1
done
for panel in data dose other exception shadow coordinates detour rare birth confirm streams
do
    for table in "$o/$panel/"*.csv
    do
        cmp "$table" "$d/$panel/$(basename "$table")"
    done
done
```

The last loop compares generated population tables to Git. The static
tables, selected recordings and historical lookups have their own
checks above. Keep the output and error logs if any comparison fails.
Exact host replay makes no portability claim for other architectures.

## Later studies in the evidence branch

These include the [selected second birth](alternative/README.md),
[full-founder repeat](../../origin_link/independent/REPLAY.md),
[resilience follow-up](RESILIENCE.md) and [date comparison](TIMING_RESULTS.md).
Run from the repository root. The following checks use saved records.

```bash
d=examples/research/duet/experience/filters/inheritance
python3 -BS "$d/../../origin_link/independent/verify.py"
python3 -BS "$d/resilience.py" "$d/resilience"
python3 -BS "$d/later.py" "$d/later"
python3 -BS "$d/timing.py" "$d/timing"
```

For complete CPU regeneration use a new directory. Build only one
study at a time. The timelines and original state digests are controls.
The resilience analysis uses the full founder evidence to establish
which origins qualify and how they performed on the original field.

```bash
set -e
o=$(mktemp -d)
python3 -BS "$d/alternative/replay.py" --out "$o/second-history"
for panel in resilience later timing
do
    python3 -BS "$d/$panel.py" "$o/$panel" --raw "$o/raw-$panel" --run --jobs 4
    diff -rq "$d/$panel" "$o/$panel"
done
```

The timing and later episode counts start immediately **after** the
fork. The birth row in later/prefix.csv covers the first 689 challenge
steps. A dead branch can have an empty endpoint digest when the driver
did not request an extinction frame. The two original later-birth
controls retain both living and dead states for comparison.

[The independent strand census](resilience_audit/README.md) checks
its tables with no arguments. Pass the raw resilience directory to
also test every endpoint against its starting strands. Run the five
additional regression tests with

```bash
python3 -BS -m unittest examples.research.duet.experience.filters.inheritance.test_followups
```
