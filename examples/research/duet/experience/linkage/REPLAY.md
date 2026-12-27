# Audit and replay memory inheritance

The [main plan](PLAN.md) and [birth follow-up](pivot/PLAN.md) have
different selection rules and different test families. Run commands
from the repository root. The study used Python 3.12.16 and g++ 14.2.0
on little-endian Linux, with no third-party Python packages or GPU.
Assertions in C++ are part of the checks. Leave them enabled.

## Audit without running the world

```bash
e=examples/research/duet/experience
g=$e/linkage
python3 -BS "$g/verify.py"
python3 -BS "$g/pivot/audit.py"
python3 -BS -m unittest examples.research.duet.experience.linkage.test_linkage \
  examples.research.duet.experience.linkage.pivot.test_pivot
```

[Verification](verify.py) checks membership and order, rebuilds every
summary from branch records and compares canonical bytes. The [window
checks](measure.py) include opportunities, switch counts, altered
coefficients, sampled choices, mutation gates, charges and demography.
All original Whole branches have to match the archived frozen
observations and the digests of all previously recorded live endpoints.
The [pivot audit](pivot/audit.py) reselects every Whole versus Rows
survival disagreement, walks the cutoff sequence, checks the donor
draws and reported changes, and rebuilds the tests on new fields. No
seed that failed to reach step 57,600 has a separate continuation
file. Those failures contribute zero under every treatment.

The offline checks can compare stored digests and recorded values.
Rechecking all world bytes or independently verifying that the first
different action was the first one requires simulation. The optional
`--archive DIR` on the main and cutoff drivers and verifiers adds
the [older panel files](../origin_link/no_new/origins.py) to the
recent schedules and the previous 1,024 origins. Among concurrent
studies, [study.py](pivot/study.py) explicitly checks the 512 growth
and 57 matched-dose assignments.

The [cross-study verifier](../verify_inheritance_studies.py) with
`--archive DIR` checked all current reservations against 6,109 prior
identifiers and each other, including the price and conditional
schedules. Neither the 4,096 main keys nor the 81,920 follow-up keys
overlapped any of those assignments. The separate historical match
in the price schedule is accounted for in the cross-study verifier.

## Test packet operations

```bash
work=$(mktemp -d)
g++ -std=c++20 -DDUET_UNITS=2 -fno-strict-aliasing -O3 \
  "$g/tests.cpp" -o "$work/check"
"$work/check"
g++ -std=c++20 -DDUET_UNITS=2 -fno-strict-aliasing -O2 \
  -DROW_REFERENCE -ftrivial-auto-var-init=pattern "$g/tests.cpp" -o "$work/refcheck"
"$work/refcheck"
```

Each [test](tests.cpp) exercises 62,720 synthetic transmissions
across widths, parental sides, laws and child IDs. An extra case shows
a changed strand can become exactly the other parental strand. The
ordinary implementation copies contiguous positions. The reference
build lists each address by function and uses a different optimization
level. Both use the same simulator and counter generator.

## Repeat one founder

```bash
python3 -BS "$e/origin_link/no_new/run.py" "$work/first" --index 0 --jobs 1
python3 -BS "$g/run.py" "$work/first/snapshots" "$work/one" --index 0 --jobs 1
python3 -BS "$g/verify.py" --raw "$work/one" --index 0
```

The index belongs to the original 1,024-key list. Here index zero is
3860000059. Continuations require an entrant. For the 781 founders
that died earlier, replay their original histories with the first
command alone.

## Rebuild all observations

Use new directories for each invocation. The `--jobs` setting affects
wall time only. The first command repeats the underlying older study
and is the most expensive step. Existing verified source snapshots
can be reused in its place.

```bash
python3 -BS "$e/origin_link/no_new/run.py" "$work/old" --jobs 4
frames=$work/old/snapshots
python3 -BS "$g/run.py" "$frames" "$work/main" --jobs 2
python3 -BS "$g/run.py" "$frames" "$work/reference" --reference "$work/main" --jobs 2
python3 -BS "$g/verify.py" --raw "$work/main" --reference "$work/reference"
python3 -BS "$g/pivot/study.py" "$frames" "$work/pivots" --jobs 2
python3 -BS "$g/pivot/audit.py" --cases "$work/pivots"
```

The main and alternate runs store one pair of CSVs per selected
entrant. The [driver](run.py) checks each decompressed entry against
the [earlier SHA-256](../origin_link/no_new/data/states.csv), writes
and compares a round-trip copy, and hashes every terminal frame,
including extinction. The first 265,472 bytes contain the native world.
For every living slot, the extended frame also has both strands, two
silent pairs, hidden values, the agent age, up to six past balances and
up to two site and intake pairs. Fee flags omitted from that earlier
format matter only in an observer. The first sampled decision is 15
ticks away and uses only the last two flags. Six previous balances
suffice for exact replay of these feedforward circuits through time.
The [restorer](experiment.cpp) asserts equality with each hidden value.

The follow-up builds on the main tables. To reproduce one selected
case, pass `--index 0` to [study.py](pivot/study.py) and compare the
resulting file directly to its counterpart under `pivot/data`. This
index uses the ordered list of disagreements, first by founder then
original field followed by fresh fields. To regenerate summaries in
new folders, add `--write DIR` to each full verification command
with all its raw inputs present. The default compares to the archive.

## Execution history

The [interruption record](../INTERRUPTION.md) preserves the initial
partial progress on 27 December 2026. A CPU host interruption lost
the underlying temporary files after checks on at least 122 entrants.
The complete assignment restarted from the same keys after the
[workspace restoration](../duplication/LOG.md). The incomplete first
attempt contributes no extra observations.

For this restart the [blank growth driver](../duplication/world.cpp)
in mode zero recreated entry frames from founders. We processed frames
as they became available, in some cases starting costly histories
early. The same `run.simulate` and `study.run_case` calls as in the
commands above were used. A temporary helper initially failed to import
the follow-up module until its full Python package name was used.
The cutoff build needed a guard on the included experiment's main
function. These technical repairs changed no treatment or assignment.
Early results for completed disagreements were kept as they arrived.
All reports use the fixed order independent of completion order.
