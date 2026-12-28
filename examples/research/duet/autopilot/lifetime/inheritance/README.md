# Eleven action histories that none of the entry controllers reproduced

In one preselected surviving world, **11 of the 487 final individuals**
made a sequence of choices that no single entry controller could match
given the same ordinary scores and the same resulting energies. All
11 inherited combinations absent at entry. **A 16-choice test would
have missed every case.** The first separation occurred at choice 19
and the last at choice 381.

The [copy study](../transmission/README.md) already showed that the
mutation freeze left room for recombination. We followed the [registered
comparison](PLAN.md) on the same survivor, 2937091394. From birth give
each of 512 entry controllers a descendant's own physical inputs and
ordinary policy scores. Keep the donor's private controller, initialized
at zero, and remove it from consideration at the first differing winner.
Each later comparison concerns those that agreed so far. Neither an
unrealized action nor a replacement agent enters the world.

| Descendant's strand pair | Members | Actual choices | Exposed to 16 | No match by 16 | No full match | Changed if private output silenced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Already at entry | 107 | 12,785 | 96 | 0 | 0 | 104 |
| Absent at entry | 380 | 53,406 | 350 | 0 | 11 | 373 |
| All | 487 | 66,191 | 446 | 0 | 11 | 477 |

Two newborns had no actions. All controllers match a zero-length
history, which carries no evidence of capacity. The 11 are members of
seven distinct pairings. Most new combinations still had at least one
entry controller able to explain their complete observed behavior.
The same individual might be distinguishable on a longer or different
history. All 249,344 entry comparisons, every actual path and every
silent control agreed across two native builds and a scalar replay.

## Example from the lowest unmatched UID

For UID 215917, 262 of the 512 entry controllers still matched after 16
actions. One remained after 380. On choice 381 the descendant gathered,
with a score of 487 against 310 for rest. The last matching controller,
from UID 173362, rested with 118 against 103 for gather. The descendant
ended that tick on 125 energy and made 392 choices overall. Its ordinary
policy alone would already have disagreed at choice three.

An [additional audit](data/last.json) checked the last matching
competitors in all 11 cases. Ten divergences were directly between
rest and gather. One was movement versus gather. Every winner at those
comparisons was strict on both sides. A difference in score alone,
a choice tie or an unrelated change of physical context cannot explain
these separations.

[Immediate physical comparison](PAYOFF.md) found five energy gains and
six losses against the last matched alternatives, summing to zero.

## Evidence boundary

The histories condition on the **same descendant body, costs, native
policy and inputs**. A donor that had taken another action might have
lived a different life. We did not allow diverging paths to influence
the reference history. Selection for endpoint survival, shared descent
and one historical world prevent estimates of prevalence or benefit.
We do not know whether these combinations occurred before 57,600 or
improved adaptation. No claim of lifetime learning follows.

## Reproduction

[Member rows](data/individuals.csv) give the first choice where no
entry match remains. Zero denotes no observed separation. The
[summary](data/summary.json) retains every prefix count for the first
example. The choices files contain UID, age, then one action, energy and
seven base scores per step. Each [comparison row](data/matches.txt)
contains UID, the first silent disagreement and the first disagreement
for each controller in entry file order. Zero means no disagreement.
The first command below also checks every counterfactual. Omit
`--full` for the faster recount and first-example check.

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.inheritance.run --full
python3 -BS -m examples.research.duet.autopilot.lifetime.inheritance.last
work=$(mktemp -d)
python3 -BS -m examples.research.duet.autopilot.lifetime.inheritance.native --work "$work"
python3 -BS -m examples.research.duet.autopilot.lifetime.inheritance.run --work "$work"
```
