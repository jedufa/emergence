# Which birth mattered?

In the [selected replay](../cockpit/PLAN.md), the first child had no
living descendants at the end. Cancelling that birth killed the
population. Cancelling the same birth and leaving its number unused
left 512 agents alive. An intervention on a birth can change later
random draws even outside the affected family.

## Two beginnings

Seed 4120010332 was the first [screen](../opening/RESULTS.md) case in
order where ordinary eligibility failed and the 2,400-step window
succeeded with independent policies. [Rebuild the two recordings](../cockpit/README.md)
to see the difference. This is a separate world from the later
[comparison circuit](../origin_link/RESULTS.md).

At step 8 agents 18 and 19 both gathered. They began with 65 and
58 energy, reached 70 and 62, and each gave 15 to newborn 257 at
cell 1009. They finished with 55 and 47. Without the opening they
were ineligible. In the ordinary world founders 135 and 234 produced
its first child at step 89. That population had just 25 births
and died at step 765. Under the opening, those **same two founders**
had already produced child 268 at step 82 in the same cell, 166.
This was the earliest birth in the ancestry of the 462 living
agents at step 4,800. All 462 descended from this child. Only
2,629 of 9,818 births were represented in these pedigrees. All
nine contributing founders were ancestors of everyone. There were
5,827 births after gatherers stopped being eligible.

The [interventions](PLAN.md) were chosen after seeing this example.
Cancelling 257 before either parent paid, with ordinary reuse of the
identifier, led to extinction at 1,162. Retiring 257 while cancelling
exactly the same event led to survival at capacity. In both runs
the original parents later reproduced together three times. Cancelling
268 led to survival with either convention. A retrospective family
tree alone is an unreliable guide to which event to intervene on.

## All 66 opening successes

The table gives populations alive at 4,800. The last two columns keep
the specified child and skip one or two subsequent IDs immediately
after it. Each row begins with a 100% success rate by construction.

| Target | Eligible worlds | Veto, reuse ID | Veto, retire ID | Skip one | Skip two |
| --- | ---: | ---: | ---: | ---: | ---: |
| First child | 66 | 34 | 35 | 34 | 30 |
| First, with no descendants alive | 49 | 27 | 27 | 24 | 22 |
| First, represented | 17 | 7 | 8 | 10 | 8 |
| Earliest represented birth | 66 | 28 | 31 | 40 | 38 |

The two counts of 27 hide **22 disagreements out of 49**, eleven in
each direction. Skipping two numbers preserves parity for a fixed order
of births and still eliminated survival in 36 of 66 cases. New IDs
also determine addresses for segregation and mutation. Rankings and
the order of later events can change. This comparison cannot isolate
one random source, and sensitivity in selected successes gives no
net population effect.

In 65 cases the ordinary world had failed. Giving just the two
founders of the earliest represented child gathering eligibility on
its exact birth step led to 53 births of that pair on that step but
only 3 surviving worlds. Extending their eligibility through 2,400
gave 55 on-step matches and 6 surviving worlds. Other agents retained
resting eligibility throughout. We did not force a birth or restore
the state of the earlier opening.

## A clean test of the ID input

The [fresh study](PARITY.md) repeated both mating rules on 256 new
origins, keeping IDs and all draw addresses intact until outcomes
diverged. It varied only what the action policy saw. Table entries
are distinct origins. “Two” means a child of two nonfounders by
2,400 in the opening. Wins and losses compare opening and ordinary
survival at 4,800 within each version.

| Input | Two | Opening | Ordinary | Wins / losses | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native ID parity | 194 | 60 | 4 | 57 / 1 | 4.09 × 10⁻¹⁵ |
| Zero | 197 | 68 | 2 | 67 / 1 | 4.68 × 10⁻¹⁸ |
| Founders only | 193 | 63 | 5 | 60 / 2 | 1.69 × 10⁻¹⁴ |
| Pair-balanced random sign | 196 | 48 | 2 | 47 / 1 | 3.48 × 10⁻¹² |

Paired two-sided exact sign tests exclude ties and multiply p by ten.
None of the six comparisons between native and altered inputs within
the opening passed (all adjusted p = 1). The opening advantage survives
without the bit. We cannot conclude the bit has no effect, or that it
explains the ID perturbations. All 64 alternate and 16 original-build
measurements agreed by history. Across native and founders-only
histories the first-birth and first mutual-match observations agreed.

## Reproduce

From the repository root with a fresh output directory and the
[opening panel](../opening/README.md) at `results/opening/panel.csv`.

```bash
d=examples/research/duet/experience/families
p=results/opening/panel.csv
python3 -BS "$d/run.py" "$p" results/families/data --jobs 4
python3 -BS "$d/analyze.py" "$p" results/families/data results/families/res
python3 -BS "$d/parity.py" results/parity --jobs 4
python3 -BS "$d/identity.py" results/parity results/parity/res
```
