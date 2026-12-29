# More available memory did not make these colonies better with noise

29 December 2026 · [Population design](PLAN.md) · [Lifetime design](TRIALS.md) · [Totals](results.json) · [Held-out scores](heldout.json) · [Timing audit](boundary/README.md)

A cell might sometimes do better to change its food preference
without changing what it expects from interruptions. We allowed
a third private bit. **Under noise, 77 populations had more births
with this bit available and 370 had fewer.** The 65 ties were
populations lost before branching. All 447 occupied populations
remained occupied in all four copies. The extra states did not
produce a detectable exact odd-gap strategy in any final resident.

## Physical selection

After 65,536 ticks each surviving colony had its inherited tables
duplicated and continued for another 524,288 ticks under each of
four conditions, preserving live states, pending gaps and energy.
The two access conditions had the same storage and proposed edit
mechanism. The active branch could enter all eight states. In the
masked branch the high bit of each new state was ignored. This
changes the impact of mutations. It is not a clean measure of the
price or universal value of an extra bit.

| Spontaneous food changes | States | Births | Energy deaths | Displacements |
|---|---:|---:|---:|---:|
| None | 4 | 948,969,824 | 16,972,382 | 931,997,441 |
| None | 8 | 947,958,663 | 19,155,725 | 928,802,938 |
| Before 1 in 32 signed offers | 4 | 690,143,292 | 21,874,730 | 668,268,563 |
| Before 1 in 32 signed offers | 8 | 682,308,912 | 26,310,915 | 655,997,998 |

Unexpected changes cost the active branch 7,834,380 births relative
to masking, versus a deficit of 1,011,161 in quiet worlds. For each
pool we also computed the noisy difference minus the quiet difference.
The sign prediction for that interaction passed with 282 positive,
165 negative and 65 tied. The total nevertheless went the other way.
Gains summed to 21,280,543, losses to 28,103,762. The sign test
measures direction across pools, without measuring magnitude. The
directional birth prediction within the noisy condition itself failed.
The fixed capacity means births often replace other living cells.

## New individual histories

We challenged each occupied final draw on 64 noisy lives with 48
scheduled returns each. Active tables scored 925,596 correct returns
versus 940,986 with masking across all 447 occupied pairs. On the
paired populations 129 improved, 185 worsened and 133 tied. All 65
absences add ties to the assigned comparison. The net energy difference
was −304,160. Fewer copies were alive at the end, 27,405 versus
27,771. Both forecasts of a gain on these new lives failed.

In the active noisy arm 159 draws passed all three ordinary repeated
history probes. Zero passed those and the independent-change test.
The four-state switch can make exactly that sort of mistake.
The [designed comparisons](../caution/README.md) show that different
updating can help in this setting at sufficiently low prices. The
result above reflects the specified population, encoding, mutation
and time budget. It does not show that learning under noise is
impossible.

## Reproduce

Use the repository root and new directory names. The main ledgers
use the normal simulator timing. Read the [boundary note](boundary/README.md)
before comparing implementations.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.noise
d=examples/research/duet/autopilot/lifetime/d2/colonies/shifts/noise
python3 -BS -m "$m.generate" copies --jobs 4
diff -qr copies "$d/ledger"
python3 -BS -m "$m.read" copies | cmp - "$d/results.json"
python3 -BS -m "$m.assay" copies | cmp - "$d/heldout.json"
```
