# Selected one-bit tables in isolated W32 bodies

29 December 2026 · [Plan](PLAN.md) · [Selected tables](../bit/selected.json) ·
[Paired results](results.json) · [Earlier physical control](../../reference/README.md)

The selected full rule scored **at least 20 additional correct choices
out of 128** against both the additive and scrambled controls in every
post-switch window. The smallest gap was 15.625 percentage points.
It also gained more net energy than either control in all eight paired
copies per schedule. Both predictions passed. Granting the switch time
to the inverted control improved both scores and net energy further.

The four bodies are historical. The two schedules are new. Each body
encounters each schedule in opposite starting polarities from the same
initial state. These are eight dependent copies per arm in each family.
Each phase score covers its first 16 scheduled choices, with unexposed
positions counted as misses. A correct action is gathering on good
food or resting on harmful food. Live counts include fatal decisions.
Net energy includes all live choices over the 64-tick horizon.

| Schedule and arm | Live / 512 | Deaths / 8 | Initial / 128 | First switch / 128 | Second switch / 128 | Net | Extra cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single, full | 510 | 2 | 119 | 114 | 113 | +1,049 | +539 |
| Additive | 510 | 2 | 96 | 89 | 92 | +320 | −190 |
| Frozen at zero | 304 | 6 | 64 | 16 | 16 | −332 | −636 |
| Scrambled food | 309 | 7 | 48 | 35 | 10 | −486 | −795 |
| Feedback forced to zero | 469 | 5 | 64 | 64 | 41 | −322 | −791 |
| Invert at switches | 510 | 2 | 119 | 128 | 126 | +1,216 | +706 |
| Double, full | 510 | 2 | 122 | 106 | 110 | +1,009 | +499 |
| Additive | 510 | 2 | 93 | 86 | 85 | +247 | −263 |
| Frozen at zero | 285 | 6 | 64 | 16 | 16 | −333 | −618 |
| Scrambled food | 497 | 3 | 72 | 67 | 68 | −87 | −584 |
| Feedback forced to zero | 510 | 2 | 64 | 64 | 63 | −180 | −690 |
| Invert at switches | 510 | 2 | 122 | 128 | 126 | +1,231 | +721 |

In the single schedule each packet shuffles four combinations of
two signs. The switches follow 20 and then 28 offers. The double
schedule repeats each combination immediately, with switches after
16 and then 32 offers. Scrambling assigns quality from the other
sign. The schedules allow timing shortcuts. The privileged inversion
intervenes at both switch times.

The full rule scored **64/64 then 62/64** over the last eight positions
in the two post-switch windows of each family. Two health deaths in
each family account for the two unreached final positions. The
additive control scored 48/64 then 46/64 in both families, with the
same survival. Pooling polarities matters. For example, at the second
switch on single packets the full rule outscored the additive rule
in four copies, tied in one and lost in three. Summing opposite
polarities within each body gave four improvements.

The extra cost column subtracts one unit per live choice after the
run. This changes neither decisions nor mortality. Even charging
only the full rule leaves net margins of +219 and +252 over the
uncharged additive control. The evidence includes every paired
difference. For net energy and post-switch scores, `by_copy` and
`by_body` list positive, zero and negative full-minus-control counts.

## What the readout could observe

The [independent search](../bit/PLAN.md) selected action code 6 and
update code 100. At state zero it gathers on positive scent and rests
on negative scent. At state one these responses exchange places.
The only feedback bit is whether energy increased. At stock 8 a
good gather always increases energy and a bad one always lowers it.
On these outcomes the table flips state after a losing gather and
otherwise holds it. The audit checks this equivalence to the earlier
hand-written control on every surviving decision.

The selected additive comparator uses codes 7 and 102. It gathers
at either scent in state zero. In state one it gathers only at
negative scent. Its action table admits an additive representation
and its transition can still use feedback. Each copy starts at zero.
The schedules and mapping identities are hidden from both tables.

The [disposable readout](readout.cpp) sets two coefficients for rest
and gather before each choice. Let L and H be −1 or +1 for rest or
gather at the low and high scents. The gather weights on constant
feature 0 and scent feature 8 are (L + H)/2 and H − L. Rest uses
their negatives. The ordinary feature values 32 and ±16 therefore
give the intended action 32 points, the other −32 and the remaining
five zero. The W32 choice function selects the unique maximum.

The four bodies, inherited private dynamics, ages, hazards and
upkeep come from the same historical entries. The instrument
isolates each body, sets food and scent, silences the inherited motor
votes and supplies the two-action table and energy comparison. The
world charges gathering and upkeep normally. Fatal events count as
choices and supply no further update. The added instrument has no
native maintenance cost.

These are controlled results for an externally selected rule. They
cannot establish that the inherited controller evolved this behavior
or that it transfers to unassisted histories.

## Reproduce

From the repository root, the first two commands use public records
and synthetic checks. For the physical audit choose an empty private
directory outside the checkout. The two disposable builds reproduce
the four entries and compare the complete recordings byte for byte.
The reader checks the entry, fixture, all scores and actions, private
updates, one-bit transitions, energy, health, survival and paired
histories before exposure to different outcomes. Original identifiers
and individual trajectories stay in the private directory.

```sh
p=examples.research.duet.autopilot.lifetime.d2.physical
python3 -BS -m unittest "$p.test_physical"
python3 -BS -m "$p.run"
work=$(mktemp -d)
python3 -BS -m "$p.native" --work "$work"
python3 -BS -m "$p.run" --work "$work"
```
