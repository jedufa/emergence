# A fourth balance changed decisions. Which challenge change mattered?

Exploratory CPU follow-up on 28 December 2026. We selected three known
energy-only histories **after** the [earlier studies](../../README.md)
and fixed this design before running the new challenges. There are no
new founders. This is separate from the matched harvest experiment.

## Why separate the two changes?

At tick 57,600, the challenge raises the food spoilage threshold from
144 to 384 out of 1,024 and shifts the storage bill from pooled to
individual payment. It also freezes mutation. Founder **1667406903**
changed 9,553 sampled developmental choices under fourth-balance
substitution and entered the original intact challenge with 512 agents.
It still went extinct after 2,504 ticks. A changed decision alone cannot
tell us which environmental pressure the population can withstand.

Keep the mutation freeze throughout. I predict that restoring threshold
144 alone will allow this population to survive on both fields and
restoring pooled billing alone will not. Retain all counterexamples.
The lower threshold changes which field blocks are spoiled. Billing
changes who pays a given tick's bill. Subsequent actions, realized
costs, population size and inheritance can diverge.

## Inputs and comparison histories

| Seed | Source | Arm | Reason |
|---|---|---|---|
| 1667406903 | Energy panel | Delay | Failed despite repeated fourth-balance use |
| 1647111814 | Earlier pilot | Delay | Survived both fields and lost both with timing flattened |
| 1668221172 | Energy panel | Paid sham | Survived both fields without usable extra delays |

All use period three and energy alone. Read the original alternate field
from the selected row. Preserve this case order. Pin SHA-256 for the
[energy panel](../../energy/main.csv) to
`cda33782f980d979b8d2a8163c93dfc4deb7351f4188ec844d56655428ccdaa8`
and [earlier pilot](../../data/main.csv) to
`9cadf0cc6b72c65e5e24f8fa7069d10078b4f7b66f9fb13e7e0d4b216f3c450e`.
No pooling, hypothesis tests or estimates of frequency across these
three deliberately different histories.

## Challenges and checks

After unchanged development, cross both original fields for each seed
(original and alternate), both risk thresholds (384 and 144), both
billing rules (individual and pooled), and three separate score modes
(intact, replace the fourth balance with the latest, flatten extra
timing). This gives 24 challenges per history and 72 per build. Do not
change recorded balance, queues, price formula, inheritance, newborn
initialization or agent behavior outside these interventions. Each
challenge ends at extinction or after 14,400 ticks. Survival requires a
positive population at tick 72,000. Report all endpoint counts, durations,
charges and altered-score counts. Inspect intact survival across the four
challenge settings first, then the effects of each scoring intervention
on the same field with the same billing and risk.

Use at most four CPU workers. Require both builds to pass synthetic
checks and reproduce every selected parent row, including all five
archived challenge counters and state digests. Require all 72 endpoints,
counters and live memory digests to match across builds. Paid sham must
match intact exactly under flattening at every risk, payment and field.
Stop for a technical discrepancy, preserve failures and withhold scientific
conclusions until the checks pass.

These comparisons diagnose the conditions for persistence of three
existing histories. Survival under a gentler challenge would not explain
why a useful calculation was rare in evolution. Neither fields nor
interventions are independent replicates.
