# Which experience changes the response to a loss?

**A single naturally evolved controller used both pause placement and
older payments. On copies, changing one bit removed the effect of where
the pause fell. A different bit removed the effect of older payments.**
Both comparisons still had voluntary actions and a usable response to
a gain. The two effects converge on the same pair of decision states.

This example is the uniform draw in first-cohort After pool 13000136.
It was found by a [bounded secondary search](PLAN.md) and chosen for
the [one-bit follow-up](SEPARATION.md) because it passed both tests.
The results below concern that discovery and the first cohort. The
[full counts](outcomes.json) distinguish the cohorts and the pooled
denominator.

## What the two copies experience

A gain G brings 9, a loss L costs 10, and refusing costs one. A dash
means one to five refused blanks. A dot means a voluntarily declined B.
Every gain or loss in this example is a voluntary gather of A. Start
in row zero with energy 64. Read which food the cell would choose next
on separate copies, without taking a further step.

| Test | Keeps A after the loss | Switches to B after the loss |
| --- | --- | --- |
| Move the pause, keep the payments | G–GL | GG–L |
| Keep the pause, reorder two payments | GL–GL.GGL | GG–GL.LGL |

The first pair matches the earlier [placement experiment](../PLACEMENT.md).
In the second pair, every cue, action and pause matches. Exchange
the second and fifth payments among the seven gathers. Intermediate
balances differ. The fifth gather comes immediately before the final
shared gain and loss. Each path ends at age 8 plus
the delay, with energy 69 minus the delay. Both copies prefer A right
before that loss. Both would keep A if the last gather paid instead.

Under the actual After rule the observer's chances of receiving payment
from A at the next immediate offer are 0.781 and 0.433 in the second
pair. The controller receives neither probability. It keeps A on the
path with the higher chance. Check the [witnesses](witnesses.csv)
for both directions including contradictory examples.

### What the controller keeps

The two earlier-order paths reach the same row 2 on the first shared
gain after the pause. The difference from before the pause has already
vanished. Later the gain versus loss just before the final two shared
events gives distinct states. The common gain sends those to rows 2
and 0. From row 2 an A loss writes row 4, which prefers A. From row 0
the same A loss writes row 5, which prefers B. A test based only on
the timing of the latest blank, or only on the last gain and loss,
misses the difference. Nothing here requires preserving the full history.

The [complete edit ledger](edits.csv) covers all 168 single-bit proposals.
Eight give invalid masks. Of 160 legal edits, 129 keep both splits and
29 fall outside the clean removal or retention criteria. Exactly two
meet the stronger separation test.

- **Bit 67** changes the blank destination in row 2 from 0 to 2.
  Both placement paths now keep A. The order comparison still splits.
- **Bit 100** changes the A-gain destination in row 4 from 0 to 2.
  Both order paths now keep A. The placement comparison still splits.

Both results hold at all five lengths. The [state traces](traces.csv)
include the initial row and one digit per step. See [the edit summary](edits.json)
for both mutated tables. These interventions isolate contributions to
two particular responses. They do not prove separate modules or that
the organism gained fitness from either response.

## How common was the result in the first cohort?

The simpler primary pair uses L–GGL and G–LGL on a single food.
Only two of 512 assigned After draws could perform both histories
voluntarily across all five lengths. One, pool 13000079 on B, chose
the predicted food each time. It did not pass the GGL placement screen.
In Between the simpler histories give the same observer probability,
so a preference split would lack this calibration.

Among the 162 first-cohort After draws passing GGL, none could perform
the primary pair voluntarily. In the broader paused search, 17 could
perform a calibrated contrast, three retained different pre-loss states
on at least one such pair, one gave the predicted split and one gave
the opposite split. Across all 512 After assignments, two gave a
predicted split in the broader paused search. In Between, seven of 512
did so with that ecology's own bank. Missing opportunities are a major
limit on interpretation.

The search admits 1,011 paused pairs in After and 1,322 in Between.
At these thresholds no unpaused pair qualifies in After. Without
pauses the hidden sign cannot change there, so reordering the same
evidence does not change the observer's answer. The Between bank
has 317 unpaused pairs. Different banks and many opportunities per
table make the broader search an existence test. The [draw flags](flags.csv)
count each endpoint once. Across different pairs a cell can satisfy
more than one flag. The primary pair is also in the After paused bank.

## Reproduce

From this directory use Python 3.10 or later with its standard library.

```sh
python3 -BS test_order.py
python3 -BS examine.py
python3 -BS separation.py
python3 -BS audit.py
```

The [tests](test_order.py) check every candidate's calibration by an
independent integer calculation. A designed table and its food mirror
pass both tests. A one-bit edit in each removes the primary split
while preserving placement. None are entrants in the sampled population.

The [screen](examine.py) reads the two uniform-draw files. The [edit
analysis](separation.py) reads the discovery draw only. They verify
existing files by default. Add `--write` to regenerate. The [audit](audit.py)
replays all reported directional witnesses from raw digits and tests
each edit independently by changing a bit in the packed table. To
run the first cohort alone, use `--first` with the screen and audit
and give all three data commands a separate `--out` directory.

In the witnesses, each pre-loss row string stores one row per tested
length, including leading zeroes. A single digit denotes no pause.
In the summary, each primary probability triple lists the chance
immediately before the loss, after the loss and after substituting
a gain. An independent observer uses the actual switch hazard,
a fair starting sign and 1/8 payment error. No fitted confidence
variable, probability or clock enters the controller.

## Independent repeat

Among all 512 After assignments, four uniform draws could voluntarily
perform the primary histories. None responded in the predicted
direction. In the broader paused search, 32 could perform at least
one calibrated pair and six retained distinct pre-loss states. No
draw gave the predicted split. Among the 147 After timing responders,
14 had a voluntary calibrated pair and three distinguished the states.
None gave the split. The dual response in 13000136 remains a selected
existence result. In Between the broader paused search found nine
predicted responses and two in the opposite direction. Its candidate
set differs because the switch law changes the relevant histories.
