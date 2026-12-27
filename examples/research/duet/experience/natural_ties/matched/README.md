# What happens when the same number of decisions change?

**The survival gap narrowed sharply when the two treatments
changed equally many actions.** With only the count matched, 11 of
57 populations died after changes on tied balances and none died
after changes on unequal balances. The losses came from six origins.
Matching the direction of each change as well left every population
alive. Neither survival comparison passed its planned threshold.

A separate observation of unmodified populations identified a
specific sequence. After a successful harvest and a pause at the
same site, agents usually gathered again. These sequences accounted
for **99.93%** of the meals that replacing the third balance would
have suppressed on ties.

## What was balanced

A, B and C are the newest three personal energy balances. In the
[earlier survival comparison](../SURVIVAL.md), all 57 populations
died after replacing C with B only on A=B. All survived the same
replacement only on A≠B. On separate diagnostic
fields, a private substitution changed 4.44 times as many choices
on ties. We asked whether those choices also differed in value.

We retained all 19 selected populations and assigned [three new food
fields](PLAN.md) per origin. Histories were ordinary through step
72,000. We stopped new mutation and kept inheritance, genuine memory
updates, risk and personal bills in place for another 14,400 steps
or to extinction. Each field had one intact control and two pairs
of separately evolving populations.

For each pair one population permitted changes only on A=B and the
other only on A≠B. At each step we computed which choices would
change under C→B at their own sites, including the choices of new
descendants. The **count** rule took the same number of changes on
both sides, as many as the shorter candidate list allowed.
The **direction** rule instead did this separately for each ordered
change of action. For example, each gather→rest change on A=B
required a gather→rest change on A≠B at the same tick. Each pair
sets its own dose.

Random priority used the food key, time and agent identifier. It
had no access to payoff. The two histories in a pair jointly
determined the dose. After one side died, the survivor could
continue without further changes. Matching leaves differences in
which agents and sites are exposed, food quality and subsequent
events. Equal counts can affect different proportions of the living
population. This coupled experiment does not estimate the effect
of an independent fixed-rate intervention.

## Survival and total activity

Each row pools 57 fields. One living agent-step is one choice by
one living agent. The ending population summary includes extinctions.

| Rule | Fields alive | Ending population, median (range) | Living agent-steps | Births |
| --- | ---: | ---: | ---: | ---: |
| Control | 57/57 | 512 (507–512) | 416,281,264 | 2,494,922 |
| Count A=B | 46/57 | 509 (0–512) | 323,332,532 | 1,992,151 |
| Count A≠B | 57/57 | 512 (428–512) | 390,081,250 | 2,457,710 |
| Direction A=B | 57/57 | 512 (429–512) | 410,289,071 | 2,503,971 |
| Direction A≠B | 57/57 | 512 (403–512) | 405,222,243 | 2,457,788 |

The 11 extinctions occurred after 1,490 to 3,782 steps. Origins
3951241761 and 3955238573 lost all three fields, 3864122070 lost
two, and 3861517664, 3865815913 and 3869663776 lost one each.
The second three-field loss is particularly informative. In
[the original decision study](../README.md), 3955238573 was the
one origin where the private change altered a smaller fraction of
context-matched decisions on ties.

The [episode table](data/episodes.csv) retains every branch, including
the six calibrations marked technical. We exclude those repeats from
the analyses below. The [origin counts](data/origins.csv) combine three
fields within each independent history.

## How many choices were comparable?

Percentages below are relative to the number of steps with both
worlds alive. A candidate is a choice that would actually change.
Even when both sides have candidates, their directions can disagree.

| Rule | Both worlds alive | Both have candidates | Match made |
| --- | ---: | ---: | ---: |
| Count | 689,382 | 676,573 (98.14%) | 676,573 (98.14%) |
| Direction | 820,800 | 812,257 (98.96%) | 720,049 (87.73%) |

For each selected agent we priced both choices at its own site
with peers’ chosen actions held fixed, before reproductive transfers.
Direct loss is the immediate energy from the original action minus
that from the revised action. It can be negative. Common storage
charges cancel. Candidate counts include the full remaining history,
even after the other side goes extinct.

| Rule | Candidate changes | Applied | Applied share | Direct loss | Loss per change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Count A=B | 31,822,172 | 6,230,182 | 19.58% | 26,016,923 | 4.176 |
| Count A≠B | 8,439,183 | 6,230,182 | 73.82% | 24,138,700 | 3.874 |
| Direction A=B | 42,189,839 | 3,529,568 | 8.37% | 14,031,147 | 3.975 |
| Direction A≠B | 7,638,398 | 3,529,568 | 46.21% | 14,374,636 | 4.073 |

Every field received changes under both rules. With only count
matched, the treatment on ties cancelled 5,932,227 gathers in favor
of rest, compared with 2,195,810 on unequal balances. The unequal
treatment also converted 3,128,197 rests into gathers, compared
with just 208,111 on ties. The direction rule gave each side
2,643,650 gather→rest and 786,455 rest→gather changes. Some changes
helped immediately. Under count matching, 458,203 changes on ties
and 840,275 changes off ties improved immediate energy.

The [ordered action totals](data/directions.csv) distinguish each
kind of change. Zero means rest and five means gather. The
[within-origin differences](data/contrasts.csv) also show how the
two treatment contrasts change between rules. Such comparisons are
descriptive. Matching direction can change dose and subsequent
opportunities as well as action composition.

## The ten planned comparisons

Each [test](data/tests.csv) uses one signed difference per origin.
The three numbers count positive, negative and zero differences.
We dropped zeros for two-sided exact sign tests, used p = 1 with
no discordances and multiplied p by ten, capped at one. A forecast
needed the stated direction and adjusted p below 0.05. The sign of
the pooled total can differ from the sign in most origins.

| First minus second | Endpoint | Origins +/−/0 | Total difference | Adjusted p | Forecast supported |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control − Count A=B | Agent-steps | 19/0/0 | 92,948,732 | 3.8147e-05 | Yes |
| Count A≠B − Count A=B | Agent-steps | 10/9/0 | 66,748,718 | 1 | No |
| Control − Count A=B | Fields alive | 6/0/13 | 11 | 0.3125 | No |
| Count A≠B − Count A=B | Fields alive | 6/0/13 | 11 | 0.3125 | No |
| Count A=B − Count A≠B | Direct loss | 12/7/0 | 1,878,223 | 1 | No |
| Control − Direction A=B | Agent-steps | 19/0/0 | 5,992,193 | 3.8147e-05 | Yes |
| Direction A≠B − Direction A=B | Agent-steps | 8/11/0 | -5,066,828 | 1 | No |
| Control − Direction A=B | Fields alive | 0/0/19 | 0 | 1 | No |
| Direction A≠B − Direction A=B | Fields alive | 0/0/19 | 0 | 1 | No |
| Direction A=B − Direction A≠B | Direct loss | 9/10/0 | -343,489 | 1 | No |

Only the two comparisons of intact and tied populations on
living agent-steps met their thresholds. Even when both
direction-matched arms survived, the tied treatment still reduced
total activity relative to intact in every origin. The direct
comparisons between tied and unequal interventions gave no
consistent evidence that each changed action cost more on ties.
The original survival effect may depend on how often particular
changes occur. A fixed number of changes at fixed times, chosen
independently of either evolving population, would test another
part of this explanation.

## What the suppressed meals looked like

We also sampled every fifth step on the **unmodified** controls.
Each probe kept the actual site, policy and action key. We calculated
the ordinary choice and a private C→B choice, leaving the agents
to follow the former.

A **gain and pause** means the agent harvested positive food and
increased its energy two steps ago, then stayed at that same site
for a step with unchanged energy, no intake and no charge. Loss and
pause uses a negative harvest and an energy decrease. We kept other
ties and all A≠B decisions as separate groups. A gathering choice
privately switched to rest is a meal the intervention would have
suppressed. Some such meals would have cost energy.

| Recent sequence | Eligible | Gathered | Gather→rest | Rest→gather | All action changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gain and pause | 9,901,522 | 9,273,534 (93.66%) | 8,560,184 | 16 | 8,678,447 |
| Loss and pause | 1,153,769 | 860 (0.07%) | 16 | 114,814 | 121,877 |
| Other ties | 52,809,800 | 1,329,505 (2.52%) | 5,793 | 93,593 | 123,842 |
| A≠B | 17,878,157 | 3,452,265 (19.31%) | 1,017,260 | 615,339 | 1,916,061 |

The [observer](foraging.hpp) sampled 83,256,219 decisions. Of these
81,743,248 had sufficient age and width. A gain and pause accounted
for just 15.50% of eligible decisions on ties and **8,560,184 of
8,565,993** tied gather→rest changes. The [origin shares](foraging/origins.csv)
ranged from 99.61% to 100%. The original gathering rate following
a gain and pause was 93.66%, compared with 0.07% after loss and
pause. These are descriptive rates among agents that stayed at
the site.

The following [energy comparison](foraging/summary.csv) counts only
the gather→rest cases. Net energy is signed intake less one unit for
gathering. It measures the immediate advantage of the real gathering
choice over resting, without transfers to offspring.

| Recent sequence | Positive | Negative | No food | Net energy | Other sign, net energy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gain and pause | 7,957,817 | 443,907 | 158,460 | 33,084,779 | -4,982,185 |
| Loss and pause | 2 | 14 | 0 | -81 | 47 |
| Other ties | 4,198 | 215 | 1,380 | 2,431 | 3,333 |
| A≠B | 948,543 | 53,525 | 15,192 | 4,087,829 | 2,106,733 |

In the gain-and-pause cases the genuine signed harvest totaled
41,644,963, compared with 3,577,999 under the sign substitution.
That is an average net advantage over resting of 3.865 versus
−0.582 energy units per meal. Both [exploratory predictions](foraging/tests.csv)
held in all 19 origins. The gain-and-pause group outnumbered all
other tied gather→rest changes combined, and its genuine harvest
exceeded the alternate harvest. Both two-sided sign tests gave
p = 0.00000763 after multiplying by two in this separate family.

The [food rule](../../growth/field.hpp) has two interleaved streams
per site. The sign of a meal is shared within each stream's block
of eight opportunities. A meal two ticks after a gain uses that
same stream again, often in the same block. The intervening tick
uses the opposite stream. We repriced each opportunity with the
intervening sign while keeping today's food amount and action cost
fixed. This control cannot reproduce the history that would have
followed an actual earlier meal.

The observer recorded [window totals](foraging/foraging.csv).
Repeated observations from an individual or field are correlated.
Who stayed and chose to gather affects the sample. This sequence
is consistent with inherited use of experience. It does not show
that the agents represented alternating streams or learned their
own policy parameters within a lifetime.

## Replay and provenance

The [guide](../REPLAY.md) reproduces the raw CPU measurements and
the compact checks. Before the new fields we checked all 57 keys
against 6,201 earlier keys. The [matched plan](PLAN.md) and
[additional passive predictions](FORAGING_PLAN.md) were written
after observing some of the conditional study and before running
the new fields.

The new runner advances by one step to synchronize interventions.
We repeated earlier 14,400-step control and unrestricted-dose
trajectories as a calibration. On the first old field of each source
panel, the intact, tie-only and unequal-only arms reproduced all 13
common counts at four boundaries and the original terminal digests
where alive. The [alternate build](run.py) disabled passive
measurement, changed the temporary-history and mating implementation,
and reversed which population in a pair advanced first. All windows
and recorded native frames agreed byte for byte with the monitored
build on the two prescribed origins, including six fresh controls.
We [checked this agreement](controls.py) before analyzing the passive measurements.
[The receipt](controls.json) records canonical hashes for comparison
with the compact tables.

A C++ syntax check first found a name collision. We renamed the
local trajectory type and helper before running any new fields.
We also fixed the standalone test import path and renamed a temporary
dispatcher that shadowed Python's queue module. The dispatcher
interleaved independent jobs from the public drivers to share CPU
time. We began 3861517664 while the alternate builds finished,
checked its exact scheduled inputs and verified that its recorded
outputs and frame lengths matched the handoff. This was one run
of that assignment.

The paired driver emits both arms at each checkpoint. During the first pilot
we corrected the raw reader to group those interleaved rows by
trajectory, then tested the ordering on a synthetic pair. The
simulation and assigned keys were unchanged.

The [285 fresh trajectories](data/summary.csv) contained
1,945,206,360 choices and 11,906,542 births, with both parental
copies checked each time and no new mutation. We reconstructed
memory states and checked inherited strands in 138,132 living
agent records at the fresh endpoints. The [intervention receipt](data/records.json)
covers 1,164 windows and 16,998 transition rows including the six
calibrations. The [passive receipt](foraging/records.json) covers
228 unmodified control windows. Both compact analyses and the
raw checks passed.
