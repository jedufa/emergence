# An alternating signal survived hundreds of updates in each life

29 December 2026 · [Prediction and derivation](IMPULSE.md) ·
[Two decisions](TWO_LIVES.md) · [Calculations](impulse.json)

The fourth row in this inherited controller preserved a small change
in a balance reading. After the first three steps its magnitude was
exactly **six times** the input difference and the sign reversed at
each step. Both old readings influenced the later actions through
that same rule. The input values and directions of influence differed.

| Computation | Before the absence | After the return |
|---|---:|---:|
| Difference in one input | +15 | −3 |
| Common updates after that input | 288 | 312 |
| Predicted shift of row four | +90 | −18 |
| Recorded value at the decision | −44 | +14 |
| Value with the earlier reading changed | +46 | −4 |
| Observed shift | **+90** | **−18** |
| Compared updates from birth | 333 | 367 |
| Largest absolute unbounded state | 763 | 459 |

The [linear recurrence](IMPULSE.md) predicted every intermediate
state through the first different action in both original and edited
histories. No state hit the ±1,023 bounds. A later saturation could
erase a signal. The formula applies to this wiring while the state
remains in range. It does not imply infinite physical memory.

## How much change was necessary?

We tried every positive integer up to the largest recorded reading
in each life, including the unmodified reading. Stop at the first
different action or the decision of interest. All recorded differences
were strict and all target differences reproduced the selected switch.

| Result | Before | After |
|---|---:|---:|
| Values tried | 208 | 84 |
| Changed an earlier choice | 132 | 67 |
| No change through the target | 8 | 16 |
| Changed the target first | 68 | 1 |
| Smallest successful signed edit | +8 | −3 |

The one-unit prediction failed in both cases. In the first life
raising the reading left choices unchanged through the target and
lowering it changed a choice sooner. Neither one-unit edit changed
any choice through the target in the other life. The later delayed
effect was specific to **68 instead of 71** within this range.
These are private arithmetic probes. There is no assumption that
the world could supply every integer or that one action is better.

## Reproduce

Use the [same two recordings](TWO_LIVES.md#reproduce).

```sh
python3 -BS -m unittest "$m.test_impulse"
python3 -BS -m "$m.impulse" --work "$work" --observations "$observations" \
  --parentage "$parentage" --traces "$traces"
```
