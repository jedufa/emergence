# Does an edited newborn transmit its actual controller later?

The chained check recovered the ordinary result on **all 48,838 birth
records under sham**, including 17,086 installations. In both artificial
intact-pair schedules, a changed copy could still pass to later children
after ordinary transmission resumed.

This is a software check. The [plan](PLAN.md) fixes the parent IDs,
births and selected sides from the [archived CPU records](../../transmission/README.md).
The first half of each world's births exercises the intervention. The
second half exercises ordinary transmission from each branch's own
current parents. A-first and B-first alternate which parent to use,
starting with A and B respectively. The experiment changes the
controller attached to an existing birth, without creating or advancing
any world. Those births could be impossible in a living intervention.

## Results on the fixed pedigrees

| Historical sample | Schedule | Active installations | Ordered sequence changes | Later response differences | Final response differences |
| --- | --- | ---: | ---: | ---: | ---: |
| Full survivor | Sham | 15,860 | 0 | 0 / 21,873 | 0 / 487 |
| Full survivor | A-first | 16,625 | 7,610 | 21,843 / 21,873 | 487 / 487 |
| Full survivor | B-first | 15,455 | 7,735 | 21,843 / 21,873 | 487 / 487 |
| Fifteen later losses | Sham | 1,226 | 0 | 0 / 2,549 | 0 / 15 |
| Fifteen later losses | A-first | 1,227 | 787 | 83 / 2,549 | 1 / 15 |
| Fifteen later losses | B-first | 1,226 | 818 | 98 / 2,549 | 1 / 15 |

The active period had 21,873 births in the survivor and 2,543 in the
15 later losses. Installations depend on each arm's own width eligibility.
Ordered changes count differences from the **local** ordinary proposal
on the same birth. Later and final columns instead compare the standard
96-offset response with the separate ordinary history. The final sample
for each extinct entrant is its last living cohort. The loss before entry
has no observations. [World rows](worlds.csv) also report unordered pairs.

Why did both alternative schedules differ across the entire endpoint
of the full survivor? A [post hoc backward check](test_chains.py)
followed the 974 final copies through the ordinary tail and found only
15 source copies at the synthetic switch. For each of these 15, both
alternative schedules had already produced a sequence different from
ordinary by the switch. Every final sequence agreed with its own source
in all four arms. The 487 endpoint comparisons therefore share a much
smaller set of earlier changes. The matching counts on the two schedules
do not establish matching controllers.

## Verification

A small synthetic pedigree checks both boundaries and a width mismatch.
The [two native builds](check.cpp) then use the [same birth operation](../pilot/operation.hpp)
as the [isolated check](../pilot/README.md). Markers and silent counters
carry synthetic test values. Every birth checks current width, marker
ownership, counters, fresh state and the score panel. The [independent
scalar reconstruction](run.py) checks installation and change bits,
the ordered sequence labels and the panel difference for every arm
on every birth. [Digests](results.json) bind those streams to the builds.

Use the following commands from the repository root. The first builds
in temporary directories and needs a C++20 compiler. Omitting `--native`
recomputes the scalar check only. No timing, identity, fitness or survival
effect in the [prospective living intervention](../PROSPECTIVE.md) can
be estimated from this diagnostic.

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.pairing.chains.run --native
python3 -BS -m unittest examples.research.duet.autopilot.lifetime.pairing.chains.test_chains
```
