# Whole-block review for the D4 expansion

The [paired reader](paired.py) accepts the complete [reserved pair](expansion/README.md)
and the CPU driver's intact results. It reads files and writes JSON to
standard output. It cannot run, resume, rank for reproduction or replace
a world. Never use a nomination to open another block or stop a study.

```sh
set -e
d=examples/research/duet/d4
table="$d/expansion/b01/assignments.csv"
python3 -BS -m examples.research.duet.d4.paired "$table" --blind-only
python3 -BS -m examples.research.duet.d4.paired "$table" "$WORK/join/results.csv"
python3 -BS -m unittest examples.research.duet.d4.test_paired
```

The blind command has no results argument. [Autopilot's blind order](../autopilot/prospect/policy.py)
ranks the **entire** block by founder key before reading any outcomes.
The first rank is the audit case, even if it dies early or coincides with
a later nomination. Preserve this order and the full frozen acquisition
order. Result file order only affects the input digest. Do not rank living
entrants separately for the blind draw.

## What the report checks

Assist verifies all three reservation files. Named expansion blocks must
match the original arithmetic schedule exactly. Require one intact row per
assigned founder, field and arm. Reject missing or duplicate rows, invalid
phase or checkpoint occupancy, impossible action and intake balances and
out-of-range probes. These bounds cannot establish that the driver used
the correct geometry or that the frame hashes match actual state bytes.
Keep the independent native audit and receipt.

At ticks 2,400, 4,800, 57,600 and 72,000 compare occupancy in rotating
scattered minus static combined. [Investigator](../autopilot/finder/run.py)
copies the static outcome as a diagnostic prediction. Misses are rotating
only. False alarms are static only. Record both directions even when they
cancel. This is a retrospective comparison. Use the full assigned
denominator, including histories that miss entry. The arm summaries label
entrant-only rates separately. Intervals describe individual arms.

## Case finding

Record every positive and negative founder in each arm. Separate zero net
responses from missing opportunities. Each signal contains a signed total
and its opportunity count.

| Signal | Signed total | Opportunities |
| --- | --- | --- |
| immediate | Gain less loss in sampled private-output gather/rest switches | Such switches |
| lag3 | Gathering favored after an inferred gain less the reverse | Eligible native probes varying the third-most-recent balance |
| return | Signed intake after leaving and returning to the last harvested site | Nonempty returns |

The functional assay separately varies the second-most-recent balance.
The first two rows use ticks congruent to 7 modulo 19 during development.
The return ledger covers the full lifetime of the population. See the
[observer](observe.hpp) and [native probe](../experience/growth/field.hpp).
Neither probe establishes learning or individual fitness.

Keep the largest duration gap in each terminal discordance direction,
the largest observed total in each signed tail by arm, and the largest
absolute changes in ticks and births. Skip empty tails and zero gaps.
Break ties in acquisition order. Combine overlapping reasons under one
founder. Longer-lived or larger populations can accumulate larger totals.
These leads warrant inspection in separate copies. They provide no
independent effect estimate and do not change the primary comparison.
