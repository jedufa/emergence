# Reproduce the three growth rules

Use an unmodified checkout with Python 3.10+ and g++ supporting C++20.
Native runs used Python 3.12.16 and g++ 14.2 on little-endian Linux.
No CUDA execution is requested. The research builds copy the existing
CPU simulator to a temporary directory, apply the [fixed mating
protocol](../opening/run.py), compile there, and leave the production
engine untouched. Use a fresh output location for each run.

## Recompute from the observations

Run from the repository root after final publication.

```bash
d=examples/research/duet/experience/duplication
python3 -BS "$d/analyze.py"
python3 -BS "$d/crosscheck.py"
python3 -BS "$d/controls.py"
python3 -BS "$d/activation/audit.py" --panel "$d/data/panel.csv"
python3 -BS "$d/activation/subsets.py"
python3 -BS -m unittest examples.research.duet.experience.duplication.test_duplication
```

The [plan](PLAN.md) and [key amendment](AMENDMENT.md) control the
primary analysis. The early [traces](activation/README.md) and
[archived controller assays](access/README.md) are separate.
Partial checkpoints at 256 and 384 complete triplets deliberately
fail the final 512-triplet coverage check. Only the complete panel
can supply results. The [restart log](LOG.md) covers the earlier
attempt, replays and repairs.

## Regenerate from random starts

```bash
d=examples/research/duet/experience/duplication
python3 -BS "$d/run.py" raw.csv --jobs 3
python3 -BS "$d/analyze.py" --record raw.csv --data regenerated
python3 -BS "$d/controls.py" --panel regenerated/panel.csv --replay --output repeat.csv
cmp repeat.csv "$d/alternate.csv"
diff -r regenerated "$d/data"
```

The key check can take `--archive` with the extracted historical
evidence data directory. It compared all keys with 8,126 earlier and
concurrent identifiers at launch. Later archives can increase the
number checked. For a stopped launcher use the same command with
`--resume` after inspecting the last line. The code verifies the
complete assigned prefix, including origin and mode order. It never
drops a row or replaces a case with a new seed. Independent slices
use zero-based `--start` inclusive and `--stop` exclusive. Pass
ordered files after `--record` when combining them.

The published trial used three workers calling the same run function
with an already compiled ordinary executable. Alternate controls use
a different implementation of the mating condition, O2 in place of
O3 and initialization of automatic variables with a pattern. We
replayed the boundary indices plus the first three entrants under
each rule. Each [receipt](alternate.csv) hashes the printed [header](run.py)
and its single data row with LF endings. The five stored hashes cover
the opening, switch, ordinary, third-reading and withdrawal states.
The opening includes lifecycle records to 512 or extinction. A switch
or endpoint hash includes the native world and living memory records.
After an extinction with no entrant, all continuations are empty and
their state hashes must equal that at the switch.

For an independent check of ordinary blank growth, regenerate the
source frames as in [linkage](../linkage/REPLAY.md) and run
`python3 -BS "$d/controls.py" --frames PATH_TO_SNAPSHOTS`. The directory
contains one zlib stream per old entrant named SEED.source.z. Each
uncompressed hash must match the [prior table](../origin_link/no_new/data/states.csv).
These historical states do not contribute additional founder keys.
