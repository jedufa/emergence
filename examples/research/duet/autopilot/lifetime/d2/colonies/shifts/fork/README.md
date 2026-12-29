# Keeping one correction increased the number of offspring

29 December 2026 · [Protocol](PLAN.md) · [Results](results.json) · [Matched counts](counts.csv) · [Historical evidence](../wild/README.md) · [Inherited mutation](../selection/README.md)

An individual made a costly mistake and corrected both its preference
and its prediction for the next pause. We copied its whole colony.
In one copy we put the individual's prediction back to the old value.
Both copies kept the corrected food preference. They had the same
genome, energy, other internal state, competitors and current food.
**The copies that kept the new prediction produced about 14% more
offspring under the conditions in which they evolved.**

The difference came from one change to an acquired state. Subsequent
updates were unrestricted, including further corrections. No policy
or physical costs changed. This is a local causal test in simulated
continuations. It does not show that a particular real-time historical
birth depended on a mistake or that an entire lineage will prevail.

## Who was eligible

Replay the [original experiment](../confirmation/README.md). Select
the first qualifying surviving correction per pool, before the next
offer and before any further selection that tick. Only exact
trackers with evidence from two previous blocks qualify. Reproduce
all 6,144 archived census rows. No observations from an individual's
future entered selection. The two founder schemes use the same pool
IDs, so keep the two estimates separate.

| Founder scheme | All pools | No opportunity | Opportunity | Displaced that tick | Paired futures at each rate |
|---|---:|---:|---:|---:|---:|
| Duplicate | 1,024 | 759 | 265 | 4 | 8,480 |
| Unrestricted | 1,024 | 944 | 80 | 0 | 2,560 |

The 32 future tapes for each opportunity are paired by tick and
slot. The four immediate losses contribute zero in both copies.
Trials last 128 ticks with ordinary births, mutation and displacement.
Each row of the [counts](counts.csv) combines the tapes of a single
pool under one future rate. Counts refer to actual focal births even
if the child is quickly displaced. Signs compare totals within each
pool. The two-sided sign test treats discordant pools as the units.
It is a test of direction under the balanced-sign null. The 32
futures are repeated measurements.

## What happened

| Founders | Future rule change | Kept | Restored old | Difference per paired future | Pools favor kept / tied / favor old |
|---|---|---:|---:|---:|---:|
| Duplicate | Never | 12,921 | 11,198 | +0.203 | 257 / 7 / 1 |
| Duplicate | **1/16** | **11,742** | **10,303** | **+0.170** | **255 / 5 / 5** |
| Duplicate | 1/2 | 5,574 | 5,631 | −0.007 | 114 / 39 / 112 |
| Duplicate | Always | 1,915 | 2,737 | −0.097 | 2 / 29 / 234 |
| Unrestricted | Never | 4,143 | 3,632 | +0.200 | 80 / 0 / 0 |
| Unrestricted | **1/16** | **3,829** | **3,374** | **+0.178** | **77 / 3 / 0** |
| Unrestricted | 1/2 | 1,885 | 1,888 | −0.001 | 37 / 12 / 31 |
| Unrestricted | Always | 675 | 955 | −0.109 | 0 / 4 / 76 |

The two primary gains were **13.97%** and **13.49%**, relative to
the restored totals. Both passed the specified threshold, with
paired sign probabilities 1.05 × 10⁻⁶⁸ and 1.32 × 10⁻²³. Assigning
zero incremental births to pools without an opportunity gives
+0.0439 and +0.0139 per original assignment and future. The fair
cases show little difference, without proving equivalence. With a
certain future change, the old prediction is useful again.

In duplicated starts 7,810 paired futures reached the next return.
Keeping the prediction gave the correct action in 7,304, restoring
it in 506. At that return the focal cells gained 54,360 energy in
aggregate relative to restoring the old prediction. Only 53 of the
1,439 additional births occurred at that decision. In unrestricted
starts 2,430 pairs reached the next return, 2,287 versus 143 choices
were correct, and 18 of 455 additional births occurred then. Most
of the birth effect therefore appeared later.

This hardly changed focal time alive. The difference was −0.043
and −0.024 ticks per paired future. The final count of living focal
cells plus descendants born through post-intervention births rose
by 0.175 in each scheme. The family measure excludes preexisting
children and other relatives. Crowding can return the effect of
descendants to their parents. See the [fixed-rule check](../selection/validation/README.md).

## Reproduce

Use the repository root and fresh output paths. The original population
capture is separate from the new continuation streams. An alternative
optimization build reproduced all paired files. Source data bind
to the original ledger and the stored raw output digests.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.fork
d=examples/research/duet/autopilot/lifetime/d2/colonies/shifts/fork
python3 -BS -m "$m.capture" frames --jobs 3
python3 -BS -m "$m.play" frames futures --jobs 3
python3 -BS -m "$m.play" frames rerun --alternate --jobs 3
diff -qr futures rerun
python3 -BS -m "$m.report" frames futures --save counts.csv | cmp - "$d/results.json"
cmp counts.csv "$d/counts.csv"
```
