# A change seven readings back altered an action

[Design](../../alternation.md) · [All 512 paired copies](copies.csv) · [Audited placements](audit.json)

In one selected founder, two of 32 placements survived a 14,400-tick
challenge with slow renewal and 32 ticks per quality step. Replacing
just the seventh-most-recent energy observation with the sixth, while
holding the six latest observations and earlier state fixed, changed
a rest to a gather on the **first decision tick**. It eliminated both
surviving placements and rescued none. The controller does not observe
the shifted quality map directly. That first switch across all shifts
is the same event in the same starting population.

## How it worked

An eligible row takes energy as input and subtracts its previous
activation. Orienting it so the input is positive gives the update

    state = clip(current energy − previous state, −1023, 1023)

The action contribution uses the sign. Above zero this row favors
gather over rest. At entry, 87 of 512 organisms had at least one such
row. None had two directional rows. In the two surviving intact
placements, all 468 and all 469 living individuals had a directional
row at the end. At the selected offset 16 there were two copies of
the same input and recurrence in every final controller, with only
one of the two rows favoring gather over rest. The second row can
influence other action comparisons. Births and assortment continued
without mutation. Carrier takeover is compatible with selection on
linked traits.

A constant balance makes this update alternate between that positive
balance and zero as the individual ages. A two-reading reset acts like
a difference. Four readings can combine two differences. Large
balances can saturate. Neither a fixed age rhythm nor a fixed positive
bias sustained either original placement.

## The same control can destroy one population and rescue another

Only candidate rows change in the reconstruction and perturbation
tests. Other rows remain factual. The earlier [whole-output test](../residual/README.md)
instead changed every row at once. Four placements had been examined
before this study. Of those, only offset 16 survived intact. Of the 28
additional placements only offset 9 survived intact.

| Scoring rule | Occupied of 4 exposed | Occupied of 28 others | Preserved intact successes of 2 |
| --- | ---: | ---: | ---: |
| Intact | 1 | 1 | 2 |
| Suppress candidate | 0 | 1 | 0 |
| Keep candidate only | 0 | 1 | 0 |
| Rebuild from 1, 3, 5 or 7 readings | 0 each | 1, 0, 0, 1 | 0 each |
| Rebuild from 2, 4 or 6 readings | 0, 1, 0 | 2, 5, 3 | 0, 1, 0 |
| Age rhythm | 0 | 0 | 0 |
| Positive after first observation | 0 | 1 | 0 |
| Last difference | 0 | 2 | 0 |
| Flatten observation 2, 4 or 7 | 0 each | 0, 1, 0 | 0 each |

One-reading and constant-positive frames matched in all 32 cases.
Two-reading and last-difference frames also matched throughout.
Even windows sustained more placements than adjacent odd windows.
**Four readings supported six placements, compared with two intact**,
including five rescues and one loss. None of the controls preserved
the second intact success. Six readings on candidate rows alone lost
the original success that survived the earlier whole-output reset.

These are 512 related copies of one selected origin, 1,506,653 ticks
and 243,087,229 decisions. The result establishes action sensitivity
to an older observation. Placement dependence and the shorter successful
reconstruction complicate any claim of a net advantage. None of these
outcomes demonstrates acquisition of a new policy during life.
