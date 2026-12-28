# Reproduce the delay studies

[Results](README.md) · [Original assignment](PROTOCOL.md) ·
[Energy follow-up](ENERGY.md) · [Selection](TRACE.md) · [Vote masks](VOTES.md)

## Offline audit

From the repository root, no compiler or third-party Python packages needed.

```sh
python3 -BS examples/research/duet/experience/duplication/delay/test_audit.py
python3 -BS examples/research/duet/experience/duplication/delay/verify.py
python3 -BS examples/research/duet/experience/verify_inheritance_studies.py --section memory
```

The focused check recreates the two private source transformations, verifies
the digests, controls, assignments, arithmetic and alternate records,
reconstructs selected votes from the physical strands, and checks the
intervention controls. Native base scores are captured, not independently
recomputed from environmental features. State hashes are replay commitments.
The offline check cannot regenerate a world from a digest.

## Native reproduction

Tested with Python 3.12.16 and GCC 14.2.0 on little-endian x86-64 Linux.
Use a fresh output directory outside the source checkout. Keep assert
checks enabled. A single run writes case receipts before the summary.
Repeating a command against the same directory checks the source
fingerprint and reuses completed cases. Keep any failed attempts.
Do not start concurrent writers on the same mode and directory.

```sh
set -eu
D=examples/research/duet/experience/duplication/delay
OUT="$(mktemp -d)"
S="$OUT/primary"
E="$OUT/energy"
python3 -BS "$D/run.py" "$S" --jobs 8
python3 -BS "$D/run.py" "$S" --mode alt --jobs 7
python3 -BS "$D/analyze.py" --data "$S" --record
python3 -BS "$D/trace.py" --data "$S" --energy --mode main
python3 -BS "$D/trace.py" --data "$S" --mode main
python3 -BS "$D/trace.py" --data "$S" --mode alt
python3 -BS "$D/votes.py" --data "$S" --mode main
python3 -BS "$D/votes.py" --data "$S" --mode alt
python3 -BS "$D/votes.py" --data "$S"
python3 -BS "$D/energy.py" "$E" --reference "$S" --jobs 7
python3 -BS "$D/energy.py" "$E" --reference "$S" --mode alt --jobs 4
python3 -BS "$D/energy.py" "$E" --reference "$S" --record
for f in "$D"/data/*; do cmp "$f" "$S/$(basename "$f")"; done
for f in "$D"/energy/*; do cmp "$f" "$E/$(basename "$f")"; done
```

The live run overlapped independent jobs. The energy pilot capture used
the completed pilot prefix. The signed capture used the completed main
table while alternate checks ran. Replaying in the order above also permits
verification against the final tables. The main and alternate builds use
the same scientific implementation. The alternate changes optimization,
automatic-variable initialization and the equivalent opening eligibility
hook. Their agreement cannot detect a mistake shared by both builds.

## Source and controls

[Build adapter](build.py) applies the existing signed-observation and
opening hooks to a disposable copy. It adds [private queues](queues.hpp),
a wider bill and scoring hooks. [Transmission](inherit.hpp) uses a separate
counter address for timing. [Native driver](study.cpp) uses the same
two parental strand choices as ordinary inheritance. It copies timings
of duplicated inputs after edits. [Time-indexed replay](replay.hpp)
reconstructs each audited choice independently of the live queues, up to
three updates per row and at most 18 observations. Site truth and history
before birth are inaccessible. A separate integer impulse calculation
checks the target path against actual circuit updates from rest.

The two [historical controls](data/controls-main.csv) match the energy
and signed-harvest archives on developmental counts, bill, opening prefix,
entry and intact endpoint hashes and challenge measures. The historical
signed two-tick action probe also matches. Ordinary evolution calls no
timing RNG. Sham and delay see the same proposal law and fee function.
Changing the trajectory can change births, genes and who pays. No claim
of identical realized storage or identical draw sequences after divergence.

[Synthetic checks](tests.hpp) cover both input types, all nine combinations
of direct and internal lag from zero to two, active and sham, the ring
wrap, missing history, impulse signs, all seven scores, independent copies,
truncation, cancellation, local bounds and the maximum 18-update chain.
One initial assertion expected a substituted impulse always to vanish.
With a nonzero latest reading and sufficient age it can instead introduce
an impulse. The expected value was corrected before the new panel.
No change to the live computation was needed.

## Reading the evidence

Each row of [primary data](data/main.csv) or [energy data](energy/main.csv)
is one founder under one assigned configuration. It includes a shared
development and five continuations. Neither copied histories nor repeated
fields add independent founders. Death before a sample window contributes
zero to both primary event indicators. Columns without a branch prefix
refer to development or its boundary except for late and retained counts.

| Columns | Interpretation |
| --- | --- |
| at2400, at4800, active | Number living at the two opening checks and at 57,600 |
| exposure, extra, paid | Row-ticks, additional scalar slot-ticks and realized total energy bill |
| opportunities, proposals, eligible | Strand draws, proposals passing the rate gate, proposals with an eligible weight |
| edits, expressed | Physical timing changes, then changes whose individual reversal would change the resolved timing on that connection |
| inherited | Nonzero timing loci passed before timing edits, counting repeated transmissions |
| width, slots, carriers | Total rows, reserved scalar slots and agents with any slots at entry |
| paths, responsive | Agents with a target path to a motor contrast and those with a nonzero unit response there |
| samples, changed, timing, both | Audited late developmental decisions, target substitution switches, flattening switches and intersection |
| late_samples, late_changed, late_timing | Same sample and two switch counts in the final 3,600 intact challenge ticks |
| retained | Final agents expressing any storage delay, including sham. This does not trace a particular allele. |
| normal, cut, flat, novel, novelflat | Factual, target substituted, timing flattened, second field factual and second field flattened |
| altered | Score vectors changed on the branch, including changes with the same winner |
| prefix, entry and branch SHA-256 | Original opening, boundary and endpoint formats |
| memory SHA-256 | Combined supplement of live IDs, ages, up to 18 balances and auxiliary readings, both timing strands and queue values at entry and all five endpoints |

In particular, a target switch need not involve an added delay. Having
both switches on the same choice does not prove a common route. The
private substitutions can create histories that would not occur in a
live world. A vote can also have upstream causes in other rows.
