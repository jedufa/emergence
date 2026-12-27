# A continuous 216,000-tick simulation from original W32 founder bytes

The [plan](PLAN.md) at fdf0515 took **all four** earlier survivors
from the [intercept experiment](../bias/RESULTS.md). Three came from
2,048 starts with multiplier 1, one from 2,048 with multiplier 0 and
none from 2,048 with multiplier 32. We reused no evolved state. Every
run matched its original 28 measurement windows through tick 72,000.

The initial native row is exact. From decision one, these are CPU
experiments with an altered constant input, additional memory genes
initially absent, insertion and deletion, an energy reading, and a
designed food economy. A change of timing at 72,000 can be followed by
a return at 144,000. Each period has a mild part and a harder final
14,400 ticks. Storage is free or personally charged from 72,000 at
1/128. Nothing chooses descendants or restores lost populations.

## All four origins and two continuations per fee

Entries give living counts at 216,000 or the tick of extinction. The
ordinary schedule is 111. Changing and returning is 121. The last two
columns use paired initial conditions with the first two.

| Seed | 111, free | 111, paid | 121, free | 121, paid |
| --- | ---: | ---: | ---: | ---: |
| 3310814471 | 408 | 433 | died 130,570 | died 130,615 |
| 3312321937 | 512 | 487 | died 130,610 | died 130,682 |
| 3332869354 | 512 | 512 | died 137,017 | died 132,614 |
| 3356398932 | 512 | 511 | 512 | died 131,922 |

The planned example was the first row, paid 121. It failed. Both
builds matched the 29 original ledger entries and all 85 boundaries,
including the empty tail. No inference about survival in random
populations follows from this selected set.

## Uninterrupted survivor replay

[Follow-up](SURVIVOR.md) at 373e452, after seeing the table. The
one survivor with changed conditions, seed 3356398932 without fees,
was simulated again with no alternative branches. Its 84 windows
matched the panel. A second build applied the reduced constant in a
temporary copy of the native code. All 84 windows, 168 parity assay
rows and 85 state and lifecycle ledger entries agreed. These
digests cover recorded fields and events, not a restartable checkpoint.

| Tick | Alive | Total births | Depth at least three | Earlier effect | Recent effect | Earlier minus recent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 72,000 | 512 | 214,087 | 454 | +0.134 | +0.828 | −0.695 |
| 144,000 | 382 | 405,890 | 373 | +0.203 | +0.783 | −0.580 |
| 216,000 | 512 | 597,747 | 484 | +0.110 | +0.878 | −0.768 |

In the middle challenge, the live signed response was +0.549. Keeping
two readings killed the population in 3,726 ticks. Replacing just
the third with the second killed it in 2,492. The prior test for use
of longer history passed. On return, keeping one reading killed it
in 1,068 ticks but replacing only the second with the latest left
512 alive. So the return failed the stricter test. The standardized
preference never reversed. The unchanged 111 history stayed negative
too. The [prepared case](../cycles/RESULTS.md) is a different history.

## Why did earlier information matter despite the recent preference?

[Conditional check](CONTEXT.md) at cc52e1f after inspecting the
discrepancy. Repeat each route without branches, require all old records
unchanged, then flip the earlier harvest while fixing the latest change.
At 144,000 under 121 the average effect on gathering was +73.4 percentage
points after a flat balance, +36.2 after a gain and +4.5 after a loss.
Averaging the two moving cases recovers the earlier effect of +20.3.
Under 111 the corresponding flat and moving averages were +36.9 and
+14.0 points.

In the last two hard windows of 121, all 29,476 eligible live probes
reconcile. The 5,906 flat cases gave +72.9 points and 23,570 moving
cases +50.4. The moving cases account for most of the total effect
because they were common. Under 111 the live conditional effects were
+21.6 and +31.8 points. Identical controlled cases and naturally
encountered cases answer different questions. A flat balance alone
cannot identify a deliberate rest.

## Replay from this directory

```bash
python3 native_return/run.py primary-failure
python3 native_return/survivor.py
python3 native_return/survivor.py --direct
python3 native_return/survivor.py --control
```

The first command needs a new output directory. The other three use
temporary directories unless given --out. The archive retains all
runs, controls, copies, direct builds, assay tables and the conditional
readings under native_return. Its previous.csv supplies the earlier
measurements for the full check.
