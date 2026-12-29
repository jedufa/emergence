# A constant history restored 36 of the 37 changed choices

[Question](PLAN.md) · [Counts](results.csv) · [Earlier action analysis](../paired/README.md)

There are two different questions here. Removing all private state
changed what the agents did. Did restoring the particular observations
of food since assay entry matter? In almost every first disagreement at
stock 32 a constant balance worked just as well for restoring the action.

At each first disagreement, the body, local food, ordinary inputs and
every earlier action in the two recordings agreed. Reconstruct the
controller from the actual entry state. Replace **every** subsequent
private balance before the latest switch by 48. Then use just the
observations made since that switch, up to but excluding the decision.
The resulting action matched the intact action in 36 cases. The
remaining action matched neither copy. All 37 winners under this
replacement were unique. Twenty-one origins contributed. The excess
of matches over misses was 35 and remained at least 33 after removing
any one origin. This passes the [primary prediction](PLAN.md).

| Food stock | First disagreements | Constant from entry | Constant from zero | Reverse all but last |
|---|---:|---:|---:|---:|
| 8 | 30 | 30 | 15 | 28 |
| 16 | 31 | 31 | 20 | 31 |
| 32 | 37 | 36 | 21 | 37 |
| 64 | 32 | 29 | 14 | 30 |
| Abundant | 27 | 25 | 12 | 26 |

Columns on the right count recoveries of the intact choice. All
stocks reuse the same 126 entrants. Of 512 assignments, 384 were
lost before sampling and two between sampling and entry. Starting
with zero instead of the archived entry state reduces these recoveries.
The fixed input preserves duration, phase and the fact of positive
balances. No cue, intake or actual balance from the replaced interval
is needed to generate that constant segment. The entry state and the
current physical inputs may still carry earlier information.

## Why the totals differ

* At stock 32 the intact arm was correct 16 times at first differences
  and reset was correct 15 times. One disagreement was between the two
  windows. Counting first differences in the windows alone yields the
  [net gain of two](../paired/README.md).
* On **all 5,091 intact post-change decisions** the controller scored
  2,343 correct versus 2,321 with a fresh zero state at the latest
  switch and 2,341 with the constant history. The constant history
  reproduced 5,076 actions. Every alternative here is scored on the
  unaltered intact inputs even after it would have acted differently.
* The two physical paths shared only 5,036 decisions. Their gain of
  25 correct actions includes feedback through different bodies and
  positions. Neither the 22-point difference in the fixed-input test
  nor the gain of 25 is a measure of how much a controller learned.

## Verify

Run from the repository root. The first command checks the aggregate
accounting only. The last requires the two original verified
[living replays](../../living/METHODS.md) outside the checkout.

```sh
m=examples.research.duet.autopilot.lifetime.benefit.context
python3 -BS -m "$m.run"
python3 -BS -m unittest "$m.test_context"
python3 -BS -m "$m.run" --work "$work"
```
