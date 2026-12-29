# Reproduce the timing study

These commands start in the repository root on Linux. Use Python
3.10 or later with its standard library, a C++17 compiler and Node.js.
Run the commands in one shell. Do not disable assertions. The offline
checks do not require a credential, queue slot, GPU or remote service.

## Inspect the saved evidence

```sh
set -eu
p=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.confidence.timing
d=$(printf '%s' "$p" | tr . /)
python3 -BS -m unittest discover -s "$d" -t .
for part in populations placement draws lineages transmission selected.report \
    selected.access.competition.report exposure native.report \
    native.gate.experiment native.fixed.experiment native.gather.experiment
do
    python3 -BS -m "$p.$part"
done
python3 -BS -m "$p.exposure" --repeat
(cd "$d/order" && python3 -BS examine.py && python3 -BS separation.py && python3 -BS audit.py)
(cd "$d/capacity" && node test.js && node capacity.js)
(cd "$d/selected" && node isolated.js)
(cd "$d/selected/access" && python3 -BS census.py)
python3 -BS "$d/utility/evaluate.py"
```

The analysis commands above check existing results by default.
The population pass checks all starting assignments, census times,
fate arithmetic, digest and terminal classifications. The placement
pass recomputes the responses and observer probabilities. The
lineage passes check complete assignment order and paired effects.
The access census builds its probability solver locally. See
[the order audit](order/README.md), [individual lives](utility/README.md)
and [all proposed changes](selected/access/README.md) for additional
checks. The two compiler paths share source and random streams.
Byte equality checks implementation consistency, not independent
biological or statistical replication.

## Rebuild the digital populations

Use a fresh scratch directory. The two full cohorts are the expensive
part. Set the number of workers to suit the host. A raw file holds
four consecutive starts. Eight consecutive files are concatenated
into one 32-start text file in the repository without changing bytes.

```sh
work=$(mktemp -d)
python3 -BS -m "$p.checks"
python3 -BS -m "$p.generate" "$work/first" --jobs 4
python3 -BS -m "$p.generate" "$work/repeat" --repeat --jobs 4
python3 -BS -m "$p.generate" "$work/cross1" --cross --jobs 4
python3 -BS -m "$p.generate" "$work/cross2" --repeat --cross --jobs 4
diff -qr "$work/first" "$work/cross1"
diff -qr "$work/repeat" "$work/cross2"
for part in first repeat
do
    cat "$work/$part"/*.txt > "$work/$part.raw"
    cat "$d/$part"/*.txt > "$work/$part.saved"
    cmp "$work/$part.raw" "$work/$part.saved"
done
```

Use the same scratch path for marked families and actual newborn
exposure. These commands start from the original populations and
compare with every saved row. For the alternate builds, add
`--cross` and use different empty output locations.

```sh
python3 -BS -m "$p.families" "$work/flat" --flat
python3 -BS -m "$p.families" "$work/families"
python3 -BS -m "$p.families" "$work/crossed" --transmission
python3 -BS -m "$p.selected.generate" "$work/selected"
python3 -BS -m "$p.selected.access.competition.generate" "$work/competition"
for src in families crossed selected competition
do
    case "$src" in
        selected) dest=selected/ledger ;;
        competition) dest=selected/access/competition/ledger ;;
        *) dest=$src ;;
    esac
    for f in "$d/$dest"/*.csv
    do
        cmp "$f" "$work/$src/$(basename "$f")"
    done
done
python3 -BS -m "$p.living"
python3 -BS -m "$p.living" --repeat
python3 -BS -m "$p.exposure" --replay
python3 -BS -m "$p.exposure" --repeat --replay
```

Family presence is measured on whole matched sets of futures.
Exposure is a one-decision replay. Both include cases with no
opportunity. A benefit on one outcome need not transfer to the other.

## Historical behavior matches

```sh
python3 -BS "$d/selected/access/natural/replay.py"
python3 -BS -m "$p.selected.access.origin.report"
python3 -BS -m "$p.selected.access.origin.contrast"
```

The [birth study](selected/access/origin/README.md) also gives the
commands to regenerate each historical starting population and its
two sets of matched family futures.

## Independent W32 checks

[Native receipts](native/README.md) are public projections of the
verified service summaries. The short CPU/CUDA comparison used the
same installed version on both backends. [Public replay](native/founders/README.md)
checks terminal outcomes separately against the published engine.
The source identifiers differ, so equality of checkpoint and
assessment hashes across versions is outside the claim.

```sh
python3 -BS -m "$p.native.public_replay" --all-four --gcc14
python3 -BS -m "$p.native.founders.observe" --gcc14
for part in gate fixed gather
do
    python3 -BS -m "$p.native.$part.experiment" --replay --gcc14
done
```

These CPU diagnostics need the matching shared source. The option
above selects g++-14 locally. Omit it for the configured compiler.
The [gate](native/gate/README.md), [fixed row](native/fixed/README.md)
and [fixed preference](native/gather/README.md) directories document
every diagnostic change. No command here installs a treatment into
the running service.
