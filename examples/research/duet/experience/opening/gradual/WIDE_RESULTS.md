# Crowd-sensitive mating declined and then returned

**One unchanging local rule produced a large drop in the share of
births involving gatherers in every population that reached the
challenge.** That share rose again in each of those populations
during the challenge. All of them died. The experiment demonstrates
a change in how often a fixed rule mattered. It does not show that
this rule can guarantee lasting independence from gathering parents.

We used the [48 repeat origins](README.md#independent-repeat) again,
under both payment schemes. The [plan](RADIUS_PLAN.md) replaced a
two-neighbor limit on the four adjacent cells with a limit of eight
occupied sites among the 24 other cells in a 5 × 5 square. We call
this rule W. Each gathering parent must pass. Both parents still
need to be adjacent and meet the usual energetic and compatibility
conditions. The policy receives no new input or reward. The mating
law can loosen again if local occupancy falls.

## How much did eligibility change?

An opportunity is an unordered adjacent pair on one tick with enough
energy, opposite mating signs, both resting or gathering and **at
least one gathering**. Each opportunity is counted before reciprocal
choice and site competition. For the same pairs in the same W states
the recorder also checked whether the earlier four-neighbor rule L
would have admitted them. The L column represents this alternate
eligibility calculation, without letting it influence the state.

First use all starts, including those that soon failed. Each fraction
gives the count passing W out of potential pairs or the count of
births involving a gatherer out of all births.

| Payment and period | Admitted pairs | Births involving a gatherer |
|---|---:|---:|
| Personal, steps 1–2,400 | 19,785 / 114,167 (17.3%) | 17,529 / 27,191 (64.5%) |
| Personal, steps 2,401–57,600 | 643,056 / 12,475,246 (5.2%) | 116,016 / 1,614,754 (7.2%) |
| Shared, steps 1–2,400 | 18,619 / 105,556 (17.6%) | 16,609 / 27,175 (61.1%) |
| Shared, steps 2,401–57,600 | 479,568 / 8,698,704 (5.5%) | 81,397 / 1,113,940 (7.3%) |

Now compare the same 10 personal and seven shared histories that
reached 57,600. They use 11 distinct founder seeds. Conditioning on
survival changes the early sample. The mature window is steps
55,201–57,600 and overlaps the longer later period. Risk covers the
remaining life of each world after 57,600. Both arms then pay personally.

| History and period | Potential pairs | Pass W | Would pass L | Births involving a gatherer |
|---|---:|---:|---:|---:|
| Personal, early | 107,596 | 16.7% | 36.0% | 15,996 / 25,579 (62.5%) |
| Personal, later | 12,475,246 | 5.2% | 28.6% | 116,016 / 1,614,754 (7.2%) |
| Personal, mature | 609,475 | 6.4% | 31.9% | 3,513 / 67,772 (5.2%) |
| Personal, risk | 12,331 | 15.8% | 36.5% | 1,434 / 4,066 (35.3%) |
| Shared, early | 100,656 | 16.3% | 40.1% | 14,717 / 25,170 (58.5%) |
| Shared, later | 8,698,704 | 5.5% | 30.5% | 81,397 / 1,113,940 (7.3%) |
| Shared, mature | 416,301 | 7.0% | 34.1% | 3,205 / 46,314 (6.9%) |
| Shared, risk | 9,907 | 17.9% | 39.4% | 1,321 / 3,368 (39.2%) |

The pooled fractions weight repeated opportunities and births.
[Within matched histories](wide/changes.csv), the fraction of potential
pairs admitted fell from early to mature in 16 of 17. The exception
was personal seed 4271728403, from 561/25,544 to 3,411/73,130.
The fraction of births involving a gatherer fell in all 17, and
all 17 still had gathering parents in the mature period.

The larger neighborhood also changed *which* pairs passed. In the
mature states 57,593 would pass both rules, 10,507 only W and
278,706 only L. Consequently W admitted some pairs the old local rule
would have rejected. This comparison does not fix later partners,
births or population trajectories under a different law.

**Exploratory finding.** After seeing the aggregate challenge rates,
we [checked each entrant](wide/rebound.csv). Both the fraction of
potential pairs admitted and the fraction of births involving a
gatherer increased in all 17 from the mature period to the high-risk
period. Changes in density, behavior and the set of living agents can
all affect these counts. No test isolates their individual contributions.
There is no evidence here that the increase caused extinction.

## Survival and controls

Ten of 48 personal and seven of 48 shared histories established
rest/rest reproduction at 4,800. Those same histories reached risk.
Two and five respectively had a living deep path then. All intact
and restricted continuations failed. None of the eight [comparisons
against L and T](wide/paired.csv) passed. The smallest adjusted p was
0.25, from six wins, no losses and 42 ties on personal establishment
versus L. This extension reuses the repeat controls.

The 96 intact histories cover 1,059,710 ticks, 484,200,077 decisions,
2,790,494 births and 5,249,639 storage debits. All 3,456 reporting
rows and the 72 alternative-build rows were reproduced exactly
from the [retained observations](wide/entered_01.csv). The [geometry
check](check_geometry.py) tested both density functions at every
toroidal center with every other site individually occupied, plus
empty and full neighborhoods. During simulation, the implementations
also agreed on the density around every gathering agent meeting the
energy threshold.

[Eligibility counts](wide/eligibility.csv) · [all outcomes](wide/origins.csv) ·
[totals](wide/totals.csv) · [fingerprints](wide/records.json)

From the repository root, the first command verifies the stored
observations and the repeat controls. The remaining commands test
geometry and regenerate all observations in a new directory.

```bash
g=examples/research/duet/experience/opening/gradual
python3 -BS "$g/radius_audit.py"
python3 -BS "$g/check_geometry.py"
python3 -BS "$g/radius.py" fresh-wide
python3 -BS "$g/radius.py" fresh-wide --controls
python3 -BS "$g/radius_audit.py" --raw fresh-wide
```
