# The first harvest row

[Plan](PLAN.md) · [Paired fates](results.json) · [All worlds](worlds.csv) · [Earlier timing experiment](../gate/README.md)

All 384 assigned worlds survived to tick 2,048 when the readout kept
the row in use for each individual's first stocked harvest. The
smallest final population was 25. Holding an unrelated row fixed for
each individual gave seven surviving worlds. Simply keeping a stable
row does not account for the difference between those two policies.

These are deliberately engineered interventions on the serial CPU.
They show that the choice of readout address can make a large difference.
They do not show that the organisms evolved the intervention or learned
which food was good. The gate ignores the sign of the first outcome.
In fact, 216,392 of the 1,236,733 first stocked harvests under harvest
were spoiled. Every D4-off harvest world also survived. This makes a
simple tendency to gather an important competing explanation.

## Survival by assigned panel

Each entry is a count out of 64. Field A is 17090929, B is 18090929
and off is field A without D4. The confirmation rotation changes
timing using the same assigned origins. These panels do not give
384 independent replications.

| Panel | Harvest | Next | Blind | Shared | Zero | Active |
|---|---:|---:|---:|---:|---:|---:|
| A 1155 | 64 | 22 | 3 | 30 | 46 | 2 |
| B 1155 | 64 | 32 | 2 | 42 | 57 | 6 |
| Off 1155 | 64 | 11 | 0 | 30 | 46 | 2 |
| A 5511 | 64 | 21 | 0 | 33 | 48 | 2 |
| B 5511 | 64 | 22 | 2 | 37 | 51 | 4 |
| Off 5511 | 64 | 16 | 0 | 24 | 48 | 0 |

In every D4 panel, harvest beat both next and blind by at least the
declared seven worlds. The smallest margins were 32 and 61 respectively.
Shared also beat blind and active throughout. The data are compatible
with selection benefiting from a consistent address across descendants.

There were 1,385,715 births across the harvest assignments, 718,102
with zero, 514,712 with shared, 227,323 with next, 52,053 with active
and 28,307 with blind. Earlier extinctions shorten the time available
for reproduction. These totals describe activity in the assigned worlds.

## What the cells actually did

A row supplies a separate action bonus for each cue. The rest of the
native policy still has a vote. Reading the same row does not require
the same action on the next tick. The harvest row was *in use* during
that gather. We cannot infer from this comparison whether the row's
bonus caused that individual to gather.

All six policies use the ordinary state until and including the first
gather with food in stock. The active arm continues as usual. The other
five hold one readout address for the rest of the life. Harvest keeps
the address just used. Next keeps the one reached by processing the
first harvest. Zero keeps the initial row. Blind assigns a nonzero row
separately to each individual. Shared assigns a nonzero row common to
all individuals of the same origin. The blind addresses use the same
range and a separate counter domain with no access to row contents,
history or food. They need not occur as often as the harvest row.
The separate zero comparison tests the special initial address.

The gate counts positive, spoiled and cue-zero harvests. The private
state still updates from real observations, including later contradictory
outcomes. Only the readout ignores these later changes. Birth clears
the gate. All treatments include deaths, mutations and descendants
and keep the same costs. No charge was added for this external
instrument. This design cannot separate the effect of inherited
addresses from all differences in how often a given row is used.
The chosen blind address is fixed by UID and origin before any food
outcome. Which UIDs come to exist depends on the evolving population.

## Validation

We used the [same public CPU comparison](../gate/README.md) to check
the scientific request, assignment order, audited aggregates and ordered
terminal digest for each of the six ERG panels. A separate local build
checks the active midpoint and terminal state against the corresponding
ordinary CPU world. It reproduces both active and zero endpoints and
exposure counts from the previous timing intervention before testing
new policies in that panel. The program checks positive and spoiled
harvest effects, retention through a later opposite outcome, UID
continuity and slot reuse. The local gate state is separate from the
public engine state. No altered run yields an ERG receipt.

One ledger row corresponds to one panel, origin and policy. The first
six numerical measures and exposure counts through `returned` use the
[earlier definitions](../gate/README.md). `first_harvest_match` and
`first_next_match` count lives whose first choice following the first
harvest reads the original or updated address, respectively. The fields
`row0` through `row7` count the addresses used on that first subsequent
choice. `later_harvest_matches` counts all later decisions using the
original address. `differing_address` counts decisions using a different
row from the current state. `spoiled_first` counts lives in which the
first food was spoiled, including those ending on that decision.
Counts of lives are descriptive because the treatments change which
descendants exist. Pair labels give the first and second policies in
the order written. Survival requires any living occupant at tick 2,048.

## Reproduce

From the repository root, run

```sh
study=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.confidence.timing.native.fixed
python3 -BS -m unittest "$study.test_fixed"
python3 -BS -m "$study.experiment"
python3 -BS -m "$study.experiment" --replay --gcc14
```

The first two commands audit local data. The last rebuilds in temporary
scratch, recomputes each ordinary six-arm panel, checks the active and
zero treatments, then verifies every local assignment. One CPU worker
is used with the same pinned source and toolchain as the previous
timing experiment. It does not submit work to ERG.
