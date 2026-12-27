# A three-unit comparison that survived expensive storage

This is [the first observed 1/32 survivor](PLAN.md), seed 3710088572.
It is the only one of 48 primary personal high-cost starts still alive
at 72,000. The decision below illustrates possibility, with severe
selection on survival. The experiment supplies a starting foraging
policy, current balance input, ordered extension, energy rules and
an alternating hazard. Both added chromosomes initially have zero loci.

## A decision that can be checked by hand

At zero-based decision 68,407, agent 204139 was 168 ticks old, at site
706 on the 32 × 32 grid. The beginning balance was 47. Earlier balances
were 41 then 47. Three expressed units used the following update, with
old right-hand states read simultaneously and clipping at ±1023.
No clipping occurred in the comparison.

```text
h0(t) = −E(t)
h1(t) = E(t) + h0(t−1) = E(t) − E(t−1)
h2(t) = −h1(t−1)       = E(t−2) − E(t−1)
```

The sign of each stored value is multiplied by its seven inherited
action coefficients and the gain 96, then added to native scores.
For the two leading actions, native scores were 210 for rest and 661
for gather. The earlier reading determined which action won.

| Private test | States | Rest | Gather | Chosen |
| --- | --- | ---: | ---: | --- |
| Observed 41, 47, 47 | −47, 0, −6 | 402 | 757 | Gather |
| Replace 41 with 55 | −47, 0, +8 | 786 | 181 | Rest |
| Remove link 0 → 1, either history | −47, 47, −47 | 402 | 373 | Rest |
| Remove link 1 → 2, either history | −47, 0, 0 | 594 | 469 | Rest |

The actual action took seven energy from the site and cost one. The
agent drew no additional debit on that tick. Its new balance was 53.
We held the other two readings, native features, site and all seven
baseline scores fixed. Each maximum was unique. The hypothetical action
never entered the world. The [interactive viewer](../microscope/README.md)
contains the surrounding 51 frames from a separate recording.

## How long did it persist?

| Elapsed ticks | Alive | Depth ≥3 | All 16 cases | Exactly three units | Three units passing |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 57,600 | 512 | 179 | 37 | 153 | 21 |
| 72,000 | 504 | 497 | 212 | 316 | 137 |
| 115,200 | 477 | 471 | 219 | 142 | 47 |
| 230,400 | 477 | 474 | 138 | 209 | 70 |

Every census tested all four orders of gain/loss and all four pairs of
past fee events at fixed balance 64. Passing requires gathering exactly
when the earlier sign was favorable. This is stronger than demonstrating
one switch. Even at the end, most controllers failed at least one case.
In the last observed 3,600 ticks 15,446 of 16,983 eligible factual-context
probes favored gathering only after the earlier gain and none only after
the loss. This is conditional on eligible observations and behavior.

The intact path ran through 111,856,890 decisions and 686,865 births.
In a second disposable build we debited after scoring in the native serial
kernel instead of correcting scores for a prepayment. Both implementations
matched the 72 recorded windows, the 1,970 individual tests with 16 cases
each, and all six score rows plus the fee record. The unmodified native
source in the repository has no payment change.

## Thirty-two future site maps from one population

At 57,600 we changed only the future site-risk seed. In each of 32
futures the original history survived, as did a version copying reading
three over reading four. Repeating reading two backwards, or replacing
reading three alone with reading two, killed every copy. The comparison
between reading three and its neighbor constrains which delay mattered.
Each map reuses the same selected source.

Run either form from the repository root with no checkpoints.

```bash
e=examples/research/duet/experience
python3 -B "$e/thrift/replay.py"
python3 -B "$e/thrift/replay.py" --direct
python3 -B "$e/thrift/replay.py" --out case --maps --previous upkeep.csv
```
