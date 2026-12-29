# The first harvest separates two very different results

[Plan](PLAN.md) · [Paired fates](results.json) · [All worlds](worlds.csv) · [Founder observations](../founders/README.md)

The prediction failed in all four D4 comparisons. Hiding private state
until a cell first gathered stocked food did not recover even half
the survival deficit. The reverse intervention gave a large benefit.
Allowing ordinary state readout only through that first harvest and
using row zero afterwards raised survival by 44 to 51 worlds per 64
in the two D4 fields. The same direction held with D4 off.

Each entry counts worlds with at least one survivor by tick 2,048.
All five policies update the same kind of private state. Active reads
the current row. Masked always reads row zero. Wait and early allow
current-state readout only after or only through the first signed
harvest, respectively. Age hides state for the first two decisions.

| Field | Visible spans | Active | Masked | Wait | Early | Age |
|---|---|---:|---:|---:|---:|---:|
| 17090929 | 1155 | 2 | 46 | 2 | 46 | 1 |
| 18090929 | 1155 | 6 | 52 | 2 | 57 | 7 |
| 17090929, D4 off | 1155 | 2 | 53 | 0 | 46 | 2 |
| 17090929 | 5511 | 2 | 44 | 0 | 48 | 3 |
| 18090929 | 5511 | 4 | 58 | 0 | 51 | 6 |
| 17090929, D4 off | 5511 | 0 | 54 | 1 | 48 | 4 |

Across the four D4 panels, early alone survived in 189 matched
assignments and active alone survived in one. Both survived in 13
and neither in 53. Wait beat age in one panel. Early fell below
masked in just one panel. The identical totals of 46 for early and
masked in the first field concealed 11 wins on each side.

Under wait, only 22,780 of 70,275 lives reaching a decision made a
decision after a signed harvest. Under early, 476,238 of 588,274
did. These include descendants. The D4 panels reuse the same origins
under two rotations, so totals describe the assigned cases. They
are not independent replications.

The earlier observation about founders still holds. Their first
state-dependent actions usually came before a signed harvest.
Frequency alone misidentified when suppressing state readout would
help. The result supports a causal role for the policy used after
a harvest in this model. It leaves open whether row zero is special,
a stable policy matters, or the choice of a particular row matters.

## How the intervention works

The same native genome always selects its next state from the real
current state, cue and outcome. The only intervention is which row
supplies the action bonus. The extra gate is external and never mutates.
Newborns start without any record of their parents' meals. Every signed
harvest counts, including spoiled food and food gathered on cue-zero
ticks. Its effect on the gate begins on the next decision. An individual
that never harvests never opens the wait gate. A fatal first harvest
provides no later opportunity.

The data include descendants. This is a whole-world intervention on
readout timing. It changes behavior and can therefore change measured
exposure, mortality, mating, ancestry and subsequent selection. A better
survival count does not establish that the gate evolved or that a cell
learned. No energy charge was added for this external instrument.
The age control suppresses the earliest possible state effect for one
decision. It does not generally match the wait duration.

## Verification and coverage

The ordinary public CPU build reproduced the ordered digest of the final
state digests and audited counts from six ERG panels. These compare
2,304 assignments and 2,703,215 physical world-ticks. Public source and
installed source identifiers differ. Checkpoint agreement here is local
only, as described in the [founder replay](../founders/README.md).

The diagnostic runs use a separate serial build. Each original active
and masked world was checked at tick 1,024 and at its endpoint against
the ordinary public CPU replay before the three interventions in that
panel. The intervention has its own private counters. It cannot export
a native checkpoint or run on a GPU. The controller source in the
checkout remains unchanged. Each assigned world starts from its
ordinary founder initializer. Every child resets its own gate. The
fixture checks slot identity, the initial state, and birth and death
balances. Its built-in tests cover positive and spoiled first harvests,
a first decision with no feedback, the next decision and replacement
in the same slot.

One ledger row corresponds to one panel, world origin and policy.
`alive` counts all occupants at the endpoint. The binary outcome is
`alive > 0`. `started` counts lives reaching a decision. `ever_signed`
counts those reaching a signed harvest. `returned` counts those making
at least one decision afterwards. `before_receipt` counts decisions made
with no earlier signed harvest. `restricted` counts all decisions where
row zero is prescribed. `nonzero_bypassed` counts the subset when the
private state was nonzero. Bypassing a nonzero state need not change
the winning action. Each diagnostic digest binds a local policy row to
its final public-layout state. The pairs in the summary use the order
in the label. For example, an active-only survivor appears as first-only
under active_wait.

## Reproduce

From the repository root with Python, run

```sh
gate=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.confidence.timing.native.gate
python3 -BS -m unittest "$gate.test_gate"
python3 -BS -m "$gate.experiment"
python3 -BS -m "$gate.experiment" --replay --gcc14
```

The first two commands audit the retained data offline. The last
rebuilds the ordinary and local diagnostic kernels, replays all six
panels with one CPU worker, and checks every row. It needs the matching
public shared sources, little-endian Linux and GCC 14.2 for the recorded
toolchain. Without `--gcc14` the configured public compiler is used.
The original runs reused the verified ordinary 1155 rows from the
founder replay and reused compiled binaries across panels. No command
submits an ERG job.
