# A choice can emerge when inherited strands meet

In all 32 intact worlds we found children that combined two unchanged
memory strands into a response neither parent's complete memory circuit
showed in the same newborn context. In each world some of these children
required the particular combination drawn. This supplies a route for
a new behavior at birth even without a fresh change to the added genes.

The [assembly protocol](ASSEMBLY_PLAN.md) and [decision addendum](CONTEXT_PLAN.md)
replay the intact side of the [prospective study](README.md). All
**896 original windows matched**, including the natural births, carrier
selection and measurements. These are additional observations on the
same trajectories. No additional origin enters the survival test.

## What did the child receive?

At birth we tested six pairs of balances. A positive signed response
means the number of cases with gathering after a gain alone exceeded
those with gathering after a loss alone. We held the child's native
context fixed while testing each parent's complete memory circuit and
the four possible unmutated combinations of one whole memory strand per
parent. Native genes could still mutate in the child. No within-strand
crossing over was required.

| Newborn category | Mild births | Challenge births |
| --- | ---: | ---: |
| Nonpositive in the newborn test | 4,990,044 | 297,508 |
| Needed point changes at the realized lengths | 8,576 | 3,765 |
| Changing the lengths alone would suffice | 1,019 | 537 |
| Selected unmutated combination and at least one full parent positive | 722,243 | 491,367 |
| Neither full parent positive, selected pair positive before and after edits | 12,461 | 4,188 |
| Neither full parent positive, unchanged strands, multiple draws positive | 3,511 | 810 |
| Neither full parent positive, unchanged strands, only the selected draw positive | 5,404 | 1,650 |
| **All births** | **5,743,258** | **799,825** |

The two rows about point and length changes require an initial
nonpositive result for the transmitted combination and a positive
actual result. The subsequent rows require a positive response in both.
An unchanged strand matches the source length and every source allele.

Combining the last two categories gives 11,375 births, about 0.17% of
all 6,543,083. Exactly 7,054 met the single-draw criterion. Before the
shock, every world had at least one example by step 34,652. Looking
back across the two studies, in eight of 32 worlds the first single-draw
case preceded the first positive test dependent on reverting one
new point change. Building the ingredients still required earlier
mutations. This comparison is descriptive.

## Did it matter in situations the agents encountered?

For a later test we used the sampled same-site harvest probes in the
last three mild windows and all four challenge windows. The paired
decision changes only the earlier balance, preserving the later value.
Exactly one side is the factual history.

| Single-draw cohort | Mild probes | Challenge probes | Both periods |
| --- | ---: | ---: | ---: |
| Eligible comparisons | 1,953 | 2,276 | 4,229 |
| Gather after a gain only | 1,348 | 1,718 | 3,066 |
| Gather after a loss only | 0 | 0 | 0 |
| Favorable switch absent in both parental controllers | 466 | 433 | 899 |
| Favorable switch absent in the other three combinations | 457 | 407 | 864 |
| **Favorable switch absent in all five alternatives** | **436** | **399** | **835** |

The last row occurred in 25 worlds. The 835 observations are clustered
within individuals and worlds. Some combinations classified as unique
at birth could have been replaced by others in later contexts. Most of
the 3,066 favorable switches had at least one such alternative.

The battery is a limited screen. Of 1,066,520 favorable matched probes
across all birth categories, 245,949 came from agents that had a
nonpositive score at birth. They faced a different site, age, native
features or history later. We studied the intact populations here, so
these counts cannot establish how the repeated-prevention branch escaped
the veto or whether reshuffling improves average survival.

## Reproduce

From the repository root with the panel created by [study.py](study.py).

```bash
p=examples/research/duet/experience/prospective
python3 -B "$p/assembly.py" panel.csv assembly.csv --jobs 2 > cohorts.csv
python3 -B "$p/assembly.py" panel.csv assembly.csv --read --examples > examples.csv
```

The example table carries two different observations per world. The
first is the earliest qualifying unmodified single draw. The second,
with a tick and fields starting with `born_`, is the earliest recorded
decision that beat all five alternative circuits on the local test.
A zero indicates absence for that whole record. Draw order is 00, 01,
10 and 11. The first digit selects the first parent's strand and the
second digit selects the second parent's. In the decision columns,
indices 4 and 5 are the two full parental pairs. Action 5 is gathering
and action 0 is rest. Counts of probes refer to the inspection windows.
Counts of births include all windows of that phase.

| File | SHA-256 |
| --- | --- |
| assembly.csv | `10943952f33f8edbefa54e66a3a6a4881037bc75daaa7158ce96fd85a9f22323` |
| cohorts.csv | `8bec4e430266fa19991d4cec6ace932f0b467a371e934d22ecce07830a65649d` |
| examples.csv | `973bb020f064930cfee4c18fe7589a363b13852304e23e46de0053e612877834` |
