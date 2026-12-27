# Fresh comparison of blank and connected additions

The [48-origin pilot](PLAN.md) had two survivors after connecting a new
unit to its immediate predecessor. The comparison used an inspected
control set. Before the new runs, fix 64 new paired origins,
3560000033 + 30323 × i for i from 0 to 63. Keep all losses. No replacement
or tuning. Repeat technical failures on identical inputs only.

Run the exact [seven-tick cue](../seven/PLAN.md) at cap 12 in both
conditions using the same two C++ drivers as the pilot. At every
successful growth event add a blank row or a row with one +1 link from
the preceding unit on the transmitted chromosome. Retain all challenge
branches. No added motor coefficient. Start with one blank unit per
copy, trained for 57,600 ticks followed by 14,400 at high risk.

Use paired two-sided exact sign tests of discordances, including ties
in the denominator tables and excluding ties from the test. Bonferroni
adjustment over six contrasts. Require favorable direction and adjusted
p below 0.05 for each. Compare relay against blank on intact survival,
on source-end fraction of living agents at depth seven or greater,
and on signed matched response over the last three mild windows.
For the continuous metrics test the **direction** of each pair.
Missing ratios score zero. Compare relay intact survival against
repeat-six, zero-six and target. Report any observed successes.
Claim improved survival from this operator only for the first contrast.
Require all three restrictions to pass to claim useful history beyond
six under this operator. Changing the growth mutation changes the search
space and biases the model toward a delay chain.

```bash
r=examples/research/duet/experience/relay
python3 "$r/replicate.py" fresh-pairs --jobs 3
python3 "$r/replicate.py" fresh-pairs --check
```
