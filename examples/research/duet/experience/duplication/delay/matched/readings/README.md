# The third harvest still mattered when extra timing was flattened

**All five focal histories lost survival on both fields when we replaced
the third-most-recent harvest with the latest at scoring.** Each survived
both fields when we replaced only the second or fourth. This pattern held
both with ordinary timing and with extra timing flattened. It matched the
[prediction recorded before these probes](PROTOCOL.md).

The question arose from the [matched experiment](../README.md). We chose
the five for surviving both fields under both timing conditions, so this
is an exploratory mechanism check. It uses no fresh founders. The result
shows that sensitivity to an older harvest can persist without extra
timing at scoring. Ordinary transmission between rows can carry history.
The experiment does not identify which connections carried it or establish
whether extra timing helped those controllers evolve.

## Every matched entrant

Of 96 signed-harvest histories with usable delays, 27 reached the fork
and 69 had already died. We retained all 27, including five that failed
both intact challenges. Each cell below gives **survivors / losses /
rescues** out of 27. Changes are relative to preserving all readings in
the same timing condition. The fields share the same development.

| Timing at scoring | Replaced harvest | Original field | Alternate field | Both fields |
|---|---|---:|---:|---:|
| Usual | None | 22 / 0 / 0 | 21 / 0 / 0 | 21 / 0 / 0 |
| Usual | Second | 21 / 1 / 0 | 20 / 1 / 0 | 20 / 1 / 0 |
| Usual | Third | 0 / 22 / 0 | 0 / 21 / 0 | 0 / 21 / 0 |
| Usual | Fourth | 22 / 0 / 0 | 22 / 0 / 1 | 22 / 0 / 1 |
| Flattened | None | 6 / 0 / 0 | 5 / 0 / 0 | 5 / 0 / 0 |
| Flattened | Second | 5 / 1 / 0 | 6 / 0 / 1 | 5 / 0 / 0 |
| Flattened | Third | 0 / 6 / 0 | 0 / 5 / 0 | 0 / 5 / 0 |
| Flattened | Fourth | 6 / 0 / 0 | 6 / 0 / 1 | 6 / 0 / 1 |

Only two matched histories changed survival under an adjacent substitution.

- **1687572159** survived the original field alone under either timing.
  Replacing the second harvest lost that survival. Replacing the fourth
  rescued the alternate field, giving survival on both.
- **1687996995** survived both fields with usual timing and neither under
  flattening. Replacing the second harvest lost the alternate field with
  usual timing and rescued that same field with flattened timing.

## Individual focal cases and the earlier reference

The outcomes below agree across timing conditions for each listed case.
The last row comes from the [earlier study](../../data/main.csv). We
report it separately. Its dependence on the second reading cautions
against treating the third as the only influential observation.

| Source | Seed | Preserve | Second | Third | Fourth |
|---|---:|---|---|---|---|
| Matched focal | 1687442348 | Both | Both | Neither | Both |
| Matched focal | 1687619363 | Both | Both | Neither | Both |
| Matched focal | 1687701970 | Both | Both | Neither | Both |
| Matched focal | 1687843582 | Both | Both | Neither | Both |
| Matched focal | 1687867184 | Both | Both | Neither | Both |
| Earlier reference | 1647796272 | Both | Neither | Neither | Both |

## Verification

Each CPU build reproduced all 28 source rows, including the original
five challenges and all their digests. Both builds returned identical
tables for 448 challenges. Independent byte comparisons covered all
3,584 branch counters and 288,707,178 bytes of paired snapshots and
memory records. A separate Python decoder verified 476 entry and endpoint
snapshots per build. It checked the native population, identifiers, ages,
balances, observations, hidden cells and pending queues across 99,184
live records and 414,180 hidden values per build. These totals count
repeated observations of individuals across branches.

## What changed at the fork

Every branch starts from the same world within its history at tick
57,600. Challenges run for up to 14,400 further ticks. The original and
alternate fields change the challenge environment. A branch either keeps
the inherited delays active at scoring or ignores their extra ticks.
Ordinary row-to-row transmission still costs one tick. In each timing
condition we keep the actual harvest history or replace exactly one
reading with the latest at scoring. The latest is position one.

[Instrumentation](instrument.py) modifies a disposable copy of the
[existing CPU driver](../../study.cpp). It calls the same
[history reconstruction](../../replay.hpp) once for both interventions.
Missing observations retain their initial values. Private score changes
leave stored observations, timing alleles, queue updates, newborn reset,
fees, mating and mutation rules intact. Subsequent actions and realized
history can change. A loss identifies sensitivity to this intervention
over an entire challenge. It cannot be attributed to one decision.

## Reading the evidence

[Paired outcomes](data/pairs.csv) retain each case separately. `flat=1`
removes extra timing at scoring. `replace=0` preserves recorded harvests.
`original` and `alternate` mark survival on each field at tick 72,000.
`both` is their intersection. The loss and rescue flags compare each
substitution against position zero for the same history, timing and
endpoint. [Summary counts](data/summary.json) separate the matched
entrants, their focal subset and the earlier reference. The focal subset
is counted within the matched entrants.

The [primary](data/main.csv) and [alternate](data/alt.csv) build tables
use the [original counter definitions](../../REPLAY.md#reading-the-evidence).
Each row gives the source, founder, actual field key, two interventions,
eight endpoint counters and SHA-256 digests of the state and live memory.
`altered` compares the seven scores to the unflattened live controller
with the actual history along that branch. It counts decisions where
the two score vectors differ. A score change need not change the winning
action. For the joint intervention this includes both flattening and
substitution. The survival contrast uses the flattened branch without
substitution as its comparator when `flat=1`.

[Source rows from the main build](data/source-main.csv) and
[those from the alternate build](data/source-alt.csv) retain all
development counters, the original five challenges and every historical
digest. Those five branches occupy the first five slots of the extended
native loop and also belong to the sixteen combinations. Neither
replaying the same cases nor changing builds adds independent founders.

## Reproduce

From the repository root, audit the staged evidence without simulation.

```sh
D=examples/research/duet/experience/duplication/delay/matched/readings
python3 -BS -m tools.eiel assist investigate readings
python3 -BS "$D/audit.py"
python3 -BS "$D/test_readings.py"
```

For a CPU replay, use a fresh private destination outside the checkout.
The [runner](run.py) compiles both builds, runs synthetic probes, then
reproduces all branches under each build. It checks every parent row
against the original source and compares all new counters and digests.
It stops scheduling further pending work on technical failure. Preserve
the run directory to diagnose discrepancies. Use a new destination for
any retry.

```sh
private=$(mktemp -d)
work="$private/replay"
python3 -BS "$D/run.py" "$work" --jobs 4
python3 -BS "$D/audit.py" "$work" --record
python3 -BS "$D/cells.py" "$work"
for file in identity.json source-main.csv source-alt.csv main.csv alt.csv pairs.csv summary.json; do
    cmp "$work/$file" "$D/data/$file"
done
```

[Input identity](data/identity.json) binds the protocol, two input
tables, driver scripts and transformed native source receipts.
The [independent decoder](cells.py) needs the private binary snapshots.
It checks little-endian entry and endpoint records, matches each live
agent's identity and recent observations, and computes hidden cells
and pending transmissions from both chromosomes and at most 18 observed
steps. These are endpoint checks. Intermediate decisions are not
independently reconstructed. The builds share model logic.
