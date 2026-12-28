# Lifetime assessment and persistence results · 28 December 2026

## D8 fixture calibration

The frozen [observer](README.md) at 6c343f7 ran once on the held-out
seeds. Both cue label/schedule families met the scoped targets.
The pilot and held-out are different scenarios, not real organisms.

| Held-out family | Known learner passed | Any shortcut passed (of 100 scenarios) | Complete fixture exposure |
| --- | ---: | ---: | ---: |
| 0 | 91/100 | 0/100 | 700/700 |
| 1 | 94/100 | 0/100 | 700/700 |

All 1,200 null fixture trials (six controls per scenario) produced
zero pass flags. The six controls are nested within scenarios; do not
interpret as 1,200 independent environmental assignments. For zero
failing-null scenarios out of 100, the exact one-sided 95% upper
bound is 2.95% under iid sampling. Binomial uncertainty on the
positive rates remains substantial; the point targets passed, not
a claim that true sensitivity is above 90%. The held-out
[complete counts](held-out.json) retain the 15 missed positives.
The rule is a scoped candidate screen, not proof of learning and
not yet validated on native traces. Tests exercise identity, schedule,
gap, death, sham, yoke and mutation/birth accounting.

## D2 prior evolved recurrent circuit replay

The separate [registered replay](PERSISTENCE.md) reproduced every
archived chosen action at gap zero and all 4,536 checkpoint outputs
exactly in two native CPU builds and a dense independent Python
oracle. All 63 selected action-change witnesses retained different
hidden vectors through each 64-tick identical future stream. Yet
a useful action change was highly sensitive to the future inputs
and the parity of the observation tick.

| Extra identical-input ticks | Constant: changed actions | Alternating: changed actions | Bounded variation: changed actions |
| ---: | ---: | ---: | ---: |
| 0 | 63 | 63 | 63 |
| 6 | 62 | 47 | 25 |
| 18 | 62 | 46 | 16 |
| 19 | 1 | 1 | 0 |
| 20 | 62 | 46 | 8 |
| 32 | 62 | 46 | 7 |
| 64 | 62 | 46 | 4 |

Denominator is 63 selected histories per column, not independent
new origins. Both-reset and diagonal-disabled controls converge
as required: no differing hidden/score/action vectors after the
sixth common future reading without diagonals. The archived trial
already selected these first lag-seven action-change witnesses
from 256 assignments. We test only synthetic continuations with
fixed native score context, not survival or appropriate decisions
in a living organism. The 64-tick hidden effect is not necessarily
useful information; the large even/odd disparity is consistent
with alternating self-state effects and highlights a shortcut.
It is unsafe to call persistent signed state a memory of the
original reading, let alone learning.

The complete [replay census](persistence.json) binds the archived
witness CSV hash and exact output hash. Recompute with
`python3 -BS -m examples.research.duet.autopilot.lifetime.persistence`.
The native D2 assay needs an isolated agent with actual observable
cues and outcomes, explicit mapping, randomized rule changes,
no births/mutation, verified state/reset boundaries, and a
preselected reference cohort. This work opens that route; it
does not establish the D2 milestone.
