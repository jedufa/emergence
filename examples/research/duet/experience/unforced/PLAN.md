# Can an unforced native policy carry a line all the way?

## Why this test

The [founder comparison](../launch/PLAN.md) had one exceptional outcome.
In 64 trials the unchanged native initial rows generated 472 children but
no child that reproduced. Reinstating only the underlying random draws at
the overwritten action intercepts yielded one 72,000-tick survivor. Its
seed 2001120458 was selected **after** observing the result. It and all
replays of it are excluded from this prospective panel.

Use 1,024 new origins in ascending index order, seed 3000000019 + 8191 × i
for i from 0 to 1023. Keep all losses. No replacement starts, post-hoc
stopping or tuning. Retry technical failures only with identical inputs.
This design addresses rare establishment and conditions for a successful
line. A small number of survivals may be inadequate to distinguish policies.

## What changes

All worlds use the [blocks ecology and growth rule](../growth/PLAN.md),
including the one-number unpriced sensor, index order and one blank
unit per founder. Start with the unmodified native layout, reserves,
health, sexes, non-sex traits and site fields. Use the same fee,
60 eligibility, offspring energy 30 and both mutation processes.
Founders are endowed with large reserves. They can reproduce before
ever gathering. There is no supplied energy threshold or foraging rule
in their policy. The native action features, rest-mediated reproduction,
hazard, balanced transfer and the new architecture are still supplied.

* **Bare** starts with a byte-checked native W32 state row. It retains
  the strong +100 policy intercepts. The transition still includes
  the research extensions above.
* **Free** restores the exact −2 to 2 initialization draws that had
  been overwritten by those +100 policy weights. All 112 native alleles
  per copy are now the original random draws. No later reset or seeding.
  The extra genome may grow from one unit to six and shrink again.
* **One** starts like free but the extra genome cannot exceed one unit.
* **Recent** starts like free and can grow, but cannot use older extra
  inputs at scoring. Repeat the latest reading through the available
  history on every decision. The native policy and factual updates remain.

Each trajectory gets 57,600 ticks at risk 144 per 1024 then 14,400 at
384, in the same world. Native birth and death continue. Keep 24 source
windows and four hard windows. Copy the full free world just before the
shock into four additional controls. **Mild** keeps risk 144. **Short**
faces the shock with only the latest reading. **Target** replaces the
second-newest reading by the latest. **Older** replaces the third by
the second. The last three act at scoring from the first shock decision.
Sustain the same factual input process on each diverging branch. Run the
same signed gain/loss probes as the growth study for intact conditions.

## Ten planned paired comparisons

Test the difference in event probabilities between free and bare at
five milestones. These are any birth, any child becoming a parent and
any surviving individual within or at the end of the first 2,400 ticks,
then survival at 57,600 and 72,000. For the other five comparisons use
survival at 72,000. Contrast free minus one, free minus recent, free
minus short, free minus target and older minus target. Use two-sided
exact paired sign tests conditional on discordant origins. Double the
smaller binomial tail under probability one half, cap at 1 and adjust
over all ten by Bonferroni. Report wins, losses, ties and adjusted p.
Require adjusted p below 0.05 and the stated sign for each claim.
Report 95% Wilson bounds on the first proportion for context. They are
pointwise estimates over simulated origins.

Call any separate free survivor a repetition of the possibility. For
a population-level memory advantage require free over one, recent and
short under the family rule. A single observed survival or a selected
counterfactual does not meet that standard. For greater sensitivity to
the second than the third reading require free over target and older
over target. Report all outcomes even if neither claim passes. The
discovery history, mechanistic observations, generation counts, other
controls and transferability beyond this environment remain descriptive.

## Commands

From the repository root with Python 3.10+ and g++ supporting C++20.
One uninterrupted example runs with --discovery or --one INDEX. No
external raw data, NumPy or GPU is needed. Each output must be new.

```bash
u=examples/research/duet/experience/unforced
python3 "$u/study.py" discovery.csv --discovery
python3 "$u/study.py" diagnosis.csv --diagnose
python3 "$u/study.py" panel.csv --jobs 1 > effects.csv
python3 "$u/study.py" panel.csv --check > checked-effects.csv
```

[one.cpp](one.cpp) uses the [same initializer](../launch/start.hpp) as the
diagnostic. The current [growth implementation](../growth/field.hpp)
reaches states the bare controller cannot encode. This is a new CPU
experiment, separate from the archived GPU histories.
