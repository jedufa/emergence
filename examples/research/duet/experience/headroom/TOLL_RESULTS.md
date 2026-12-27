# Nineteen histories survived a new personal charge for memory

At the same instant that foraging became riskier, each animal began
paying one energy per decision with probability equal to its current
expressed width divided by 128. **19 of 48** paid histories survived.
With the same charge rule and the seventh sign replaced at scoring,
**none survived**. This meets the [planned paired criterion](TOLL.md)
with 19 wins, no losses and 29 ties. The two-sided exact sign test
gives p = 3.81 × 10⁻⁶.

The 57,600 earlier ticks had free storage. This answers a question
about surviving a newly imposed charge. The experiment leaves open
whether the mutation route would still be found with costs from the
beginning. It uses the same prepared foragers, move mutation, supplied
site sign and 48 seeds as the [primary panel](RESULTS.md). It borrows
the personal payment cadence from the [opening challenge](../opening/LONG_PLAN.md).
The two studies otherwise differ in their founders, environments
and information.

## Challenge outcomes

All 1,344 original source and free challenge rows matched before
interpretation. Both new continuations copied the full population at the
risk increase. Mutation, selection and ordinary memory updates continued.
Elapsed times below start at tick 57,600. Mean duration includes the
survivors' full 14,400 ticks. Loss times refer only to extinctions.

| Condition | Survivors | Mean duration | Median time to loss | Range of loss times | Births |
| --- | ---: | ---: | ---: | ---: | ---: |
| Free replay | 22 | 7,160.85 | 965 | 647–2,377 | 870,100 |
| Paid | 19 | 6,576.15 | 832 | 639–12,421 | 696,366 |
| Paid with age seven replaced | 0 | 811.46 | 784 | 583–1,043 | 10,491 |

Eighteen histories survived both the free and paid challenge. Four
survived only free, one survived only paid and 25 died under both.
There was no planned test of the difference between free and paid.
The first intact survivor, index 0, still survived with the charge.
The selected strong-response history at index 34 lasted 12,421 paid
ticks and then died. A large response before the shock does not
guarantee survival under the new burden.

## Actual payments

The existing personal lottery was keyed by the decision and agent ID.
For every living occupant the observer checked the intended bill
against the actual change in energy before the action. It also checked
that the winner was unchanged after compensating the native scores
for the debit on ticks 7 modulo 19. These sampled comparisons include
both paid and exempt animals. For the intact arm, the ordinary decision
audit also checked the executed action against the pre-payment choice.

| Measurement | Paid | Paid with age seven replaced |
| --- | ---: | ---: |
| Decisions assessed | 120,030,498 | 4,655,139 |
| Summed width across decisions | 1,075,093,185 | 31,441,459 |
| Units billed and actually debited | 8,396,424 | 246,271 |
| Sampled choices checked | 6,313,904 | 237,262 |
| Of which paid that tick | 441,774 | 12,604 |
| Expected cost per decision given exposure | 0.06998 | 0.05277 |
| Actual cost per decision, pooled | 0.06995 | 0.05290 |
| Actual cost per decision, equal seed weight | 0.05557 | 0.05314 |

Pooled cost gives more weight to long-lived, populous histories.
The two branches follow the same rule, but pay different amounts as
their populations and widths diverge. The age substitution changes
the score vector on 616,387 occasions. A score change need not
change the winning action.

## Reproduce or verify

Use the [primary experiment](README.md) to create the supplied
`panel.csv` first. The stress test reads that file in the parent of
the new output directory. To regenerate from the 48 initial seeds
and check the data, run from the repository root.

```bash
D=examples/research/duet/experience/headroom
python3 -BS "$D/toll.py" my-headroom-run/toll --jobs 2
python3 -BS "$D/toll.py" my-headroom-run/toll --check
```

With the archived data only the second command is needed. It validates
all free windows, assesses the payment totals and regenerates the
per-origin summary, contrasts and duration tables. The direct energy
and action checks run inside the simulation.
