# What the living scent assay can test

**A designed feedback rule can earn energy here. The inherited readout
cannot reverse the immediate rest/gather mapping on matched scent
pairs.** Both statements concern the [isolated CPU assay](../ecology/PLAN.md).
The [control](PLAN.md) is supplied software, with an explicit choice of
scent, actions, and update. It did not evolve. The production engine,
inherited controller and earlier records remain unchanged.

## Why this exact reversal is blocked

Take two copies of the same pre-choice state. Vary only the current
scent feature, from −16 to +16. Keep previous feedback, site conditions,
energy, health, time, identity and the controller fixed. Let D be the
gather score minus the rest score. The [native score loop](../../../../../../engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu)
and [upkeep correction](../../../experience/upkeep/price.hpp) give

```text
D(x) = B + (w[gather,8] − w[rest,8]) × x
D(+16) − D(−16) = 32 × (w[gather,8] − w[rest,8])
```

All dependence on previous experience is in B. Private memory receives
the resulting energy **after** the choice. See the [event order](../../../experience/growth/field.hpp)
and [physical observer](../ecology/probe.cpp). The slope is fixed
throughout an individual's evaluation. Random ties are disabled and
rest has the lower index. Rest at low scent and gather at high scent
therefore require D(−16) ≤ 0 < D(+16). Gather at low and rest at high
require D(+16) ≤ 0 < D(−16). These require opposite signs of the same
fixed slope. The other five actions can displace an endpoint. They
cannot reverse this order.

Memory can move the threshold, change a winner at one cue, or suppress
a response. A sequence of different states could still produce high
accuracy. The result says nothing general about learning, multi-step
responses, other readouts, random ties or the [detached assay](../reversal/README.md)
where the cue updates the recurrence **before** scoring. The latter
has its own [sample-specific proof](../reversal/BOUNDS.md).

## Positive control in the same living world

Start with one sign set to +1. It determines which scent elicits
gathering. For the energy rule, reverse that sign only after a gather
costs the agent energy. No signal tells it when the rule changes. It
has to experience a loss to correct its choice. The stronger assumption
is in the design. We supply the two actions, a binary rule, previous
energy and action, and a way to change the sign. We leave all native
charges in place and charge nothing for this extra software.

The [two builds](data/summary.json) agreed exactly on **6,076 live
choices in 96 copies**. Each row describes eight copies at **one**
stock, with 560 scheduled decisions and 128 scheduled choices per
scoring window. Stock 8 and abundant gave identical totals in every
column. The new readout ignores stock and both endpoints supply a full
harvest. Keep those paired observations separate.

| Supplied rule | Live | Gather | Changes used | Deaths | Net energy | Initial /128 | First switch /128 | Second switch /128 | Both actions in both full windows /8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Energy loss on gather | 558 | 279 | 20 | 2 | +1,147 | 121 | 110 | 111 | 6 |
| Energy bin fell on gather | 558 | 276 | 20 | 2 | +1,096 | 118 | 106 | 109 | 6 |
| Privileged signed harvest | 558 | 279 | 20 | 2 | +1,147 | 121 | 110 | 111 | 6 |
| Fixed sign | 362 | 183 | 0 | 4 | −86 | 64 | 16 | 48 | 4 |
| Any loss including upkeep | 558 | 278 | 28 | 2 | +1,094 | 117 | 110 | 108 | 6 |
| Energy rule, scrambled food | 444 | 237 | 120 | 5 | −334 | 62 | 44 | 32 | 3 |

The exact energy rule matched the signed harvest path at every step.
It beat both the fixed and scrambled controls in each post-change
window. Coarsening energy to the ordinary bins retained much of this
benefit here. Counting upkeep while resting produced eight extra changes
and tied the energy rule at the first reversal. We count a change only
when it can affect a subsequent decision. Correctness uses the first 16
scheduled opportunities per phase, with unreached choices counted as
misses. Deaths include the terminal decision.

UID 174437 died with **150 and 167 energy** in the two energy-rule
polarities. Its health fell to zero after 63 of 64 steps. It never moved
away. The other three UIDs finished both polarities. These are four
previously studied histories, with repeated conditions and no fresh
founders. A feeding strategy alone did not secure survival. No test
here demonstrates general need regulation or heritable learning.

## Replay

From the repository root, run

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.reference.run
python3 -BS -m examples.research.duet.autopilot.lifetime.reference.run --replay
```

The first command audits every archived step and regenerates the
[per-copy table](data/branches.csv). The second also builds both
disposable observers and reconstructs every historical entry and fork.
The exposed score rows in the transcript describe the substituted
readout. The entry retains the historical policy for identity checks.
