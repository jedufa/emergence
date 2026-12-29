# A change in the environment all but removed one timing shortcut

29 December 2026 · [Protocol](PLAN.md) · [Results](results.json) · [Rows](counts.csv) · [Equal opportunities](opportunities.json) · [Entirely new lengths](unseen.json)

**Including occasional three-tick pauses during evolution reduced
the three-step decision pattern from 95 draws to one in 256 paired
starts.** The new populations had more correct returns when every
pause in the test was a multiple of three. They lost ground on seven
and eight. A uniform mixture of all four unfamiliar lengths gave
a smaller gain.

## Change one aspect of experience

Take the first 256 starts of the [replication](../repeat/README.md).
Keep the same warm populations, the same mutation machinery and
the same access to eight states. In the first condition every new
pause lasts one, two, four or five ticks. In the second, replace
a random fifth with a pause of three ticks. Both distributions
average three. The second has lower variance. No target rule,
action label or test score influences reproduction.

Both groups retained the same 224 occupied pools. There was one
random draw per occupied pool. Include all absent draws as zeros.
Each draw faced the same 64 lives, with 48 planned returns per life.
The unit for paired comparisons is the assigned population. Lives
share schedules and most cells in a pool have relatives.

## Both predictions passed

The pattern means at least one reachable state has the alternating
preferences in the [classifier](../cycles/README.md). Ninety-four
pairs lost it, none acquired it and 162 tied. The two-sided sign
probability was below 0.000001. This is potential behavior. We did
not count its frequency within each life.

On permutations of 3, 6, 9 the total correct first returns rose
from 194,114 to 262,931 of 786,432 scheduled, a gain of **8.75
percentage points** over all assignments. In 154 pairs correct
answers increased and in 64 they fell. The other 38 tied. The
paired sign probability was below 0.000001. Gains included 20,275
at length six and 23,890 at length nine. Neither was experienced
in either evolutionary setting. The largest gain per start was
2,071 and the largest loss was 1,223.

This improvement came with limitations. During evolution the
revised population produced 2,869,301 fewer births and had fewer
displacements. Its 113,736,270 births included 101,672,249
replacements. The original population contained 21 exact residents
in one pool. The revised one had [no exact resident](certificates.json).
A difference of one origin does not establish a change in the
probability of evolving the complete rule.

## Did they just live longer?

The [additional checks](OPPORTUNITIES.md) separate opportunities
from decisions. Of the 68,817 additional correct returns, 52,348
came from positions at which just one of the two copies was still
alive. At 274,656 positions reached by both, correct decisions rose
from 162,973 to 179,442, or 59.34% to 65.33%. Conditioning on mutual
survival can itself bias this comparison.

Two further tests give every occupied draw equal access.

- Continuing every policy even after simulated death yielded
  396,342 versus 434,558 correct out of 688,128. This diagnostic
  gives a 5.55-point difference among the 224 occupied pairs.
  The calculations match the primary record up to each death.
- In paired histories with opposite rules but the same recent
  evidence, the stricter score requires voluntary sampling and
  four correct answers per pair. Of 12,544 pairs per duration, the
  score rose from 1,325 to 2,947 after six ticks and from 1,549
  to 4,267 after nine. Only one original draw and no revised draw
  passed every history at all four lengths.

In exploratory schedules with only six-tick pauses, physical copies
gained 50,667 correct answers. With only nines, they gained 53,786.
Familiar three-tick gaps in the test are unnecessary for this effect.

## Is this just a different specialization?

The [wider test](UNSEEN.md) uses two new sets of signed offers and
only durations absent from *both* evolutionary distributions. All
complete lives last 558 ticks. Combining the sets within each start,
each group has 1,572,864 scheduled opportunities per comparison.

- On six and nine, the revised populations gained 70,846 correct
  returns, or 4.50 percentage points.
- On seven and eight they lost 90,354, or 5.74 points.
- On a uniform mix of all four they gained 62,323, or 3.96 points.

Both sets separately showed these directions. The difference between
the first two changes was positive in 141 starts and negative in 54,
with 61 ties. The mixed schedule alternates between duration types
within lives. Survival and carryover can make it differ from an
average of two separate scores. These checks reuse evolved draws.
The findings support a trade-off in timing sensitivity. They do
not establish which mutation mediated it or general learning across
different tasks.

## Reproduce

From the repository root, generation needs fresh folders. The
analysis commands can use the two retained ledgers directly.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.length
d=examples/research/duet/autopilot/lifetime/d2/colonies/shifts/length
python3 -BS -m "$m.coverage.generate" changed --jobs 4
python3 -BS -m "$m.repeat.pack" changed packed --n 256
diff -qr packed "$d/coverage/ledger"
python3 -BS -m "$m.coverage.report" "$d/repeat/ledger" "$d/coverage/ledger" --save joined.csv | cmp - "$d/coverage/results.json"
cmp joined.csv "$d/coverage/counts.csv"
python3 -BS -m "$m.certify" "$d/coverage/ledger" --sample coverage | cmp - "$d/coverage/certificates.json"
python3 -BS -m "$m.coverage.opportunities" | cmp - "$d/coverage/opportunities.json"
python3 -BS -m "$m.coverage.unseen" | cmp - "$d/coverage/unseen.json"
```
