# Can a duplicated row acquire the selected confidence rule?

29 December 2026 · Post-selection [plan](PLAN.md) · [Confidence model](../confidence/README.md) ·
[Graph results](results.json) · [First-hit probabilities](probabilities.csv)

**One of the 12 single-entry replacements improves the duplicate.
It leads to a local optimum.** Reaching the selected confidence
rule by single replacements requires accepting at least one neutral
change. This is a calculation on 256 tables under selection on their
exact expected energy. It does not estimate a mutation rate or the
behavior of an evolving population.

## Which changes matter?

Entries give the next signed magnitude after weak loss, weak gain,
strong loss and strong gain. The sign is relative to the old preference.
Each rule starts at +1. A rest leaves the state unchanged. The parent
(−1,+1) reverses immediately on loss. Its duplicate (−1,+1,−1,+1)
has a second row that is initially unused.

These are free-storage energies for three phases of 32 offers with
independent harvest flips of probability 1/8.

| Table | Expected energy | Consequence |
|---|---:|---|
| (−1,+1,−1,+1) | 1.125 | Exact duplicate |
| (+2,+1,−1,+1) | 10.377 | Only improving first edit |
| (+2,+1,−2,+1) | 10.490 | Only further strict gain, then stuck |
| (−1,+2,+1,+1) | 7.646 | Accessible by one simultaneous two-entry change |
| (−1,+2,+1,+2) | 14.809 | Unique target, one strict edit from the previous row |

With no cost, eight first edits tie and three lose. All eight ties
permit a path to the target without returning to the duplicate. All
six orders of the three necessary replacements work on a shortest
path. Accepting ties makes 34 tables reachable including the start.
Strict improvement reaches only the first three rows in the table.

Charging one additional unit when magnitude two becomes reachable
leaves 20 tables accessible with ties. Only six first edits now tie,
all in the unused row. On **every** successful path, the strong-loss
entry must already be +1 when the weak-gain entry first becomes +2.
The first beneficial step on such a path can start only at
(−1,+1,+1,+1) or (−1,+1,+1,+2). Three shortest paths remain.

For either price, two of 54 simultaneous two-entry replacements
improve the duplicate. One reaches the strict local optimum. The other
sets weak gain to +2 and strong loss to +1 together, enabling the
final strong-gain improvement. No two-entry jump reaches the target
directly. These jumps are excluded from all probabilities below.

## How likely is a hit?

Each proposal chooses one of four entries uniformly and replaces it
uniformly by one of the other three values. A gain is accepted, a loss
rejected and a tie accepted with the specified probability. A rejected
proposal consumes time. The table shows the probability of reaching
the target **starting at the duplicate** in the 32-offer phase law.

| Price | Tie acceptance | 3 proposals | 12 | 48 | 192 |
|---|---:|---:|---:|---:|---:|
| Either | 0 | 0 | 0 | 0 | 0 |
| Free | 1/8 | 0.000181 | 0.017570 | 0.127130 | 0.229558 |
| Free | 1 | 0.003472 | 0.078660 | 0.335455 | 0.488063 |
| Reachable | 1/8 | 0.000090 | 0.009090 | 0.074210 | 0.163942 |
| Reachable | 1 | 0.001736 | 0.046985 | 0.218793 | 0.406141 |

If duplication itself must be accepted first, multiply by the tie
acceptance probability under either price. With one initial duplication
proposal and tie acceptance 1/8, the 192-proposal values become
0.028695 and 0.020493. A separate price paid for possessing the extra
row even when unused makes duplication a loss and prevents entry.
If that duplicate is supplied anyway, this uniform cost leaves all
subsequent rankings and target probabilities equal to free storage.

## A shorter phase reverses the selection direction

At three phases of 20 offers the original parent already ties the best
two-magnitude tables at −5.625 without cost. The frozen target scores
−8.738. Neither single replacements nor direct pairs improve the
duplicate. No nondecreasing path reaches the target. There are 28
maximizers with free storage and 16 with a reachability price. Both
prices scale to 60/96 of one unit when charged. A global optimum
within this class can still have negative net energy.

## Reproduce

Two exact energy readers check every table. Breadth-first search
counts reachable states and shortest paths. The probability calculation
removes mass on first arrival and propagates the rest in integer
units of 1/96 per proposal. The CSV displays 12 significant digits.
Its target, optimum and above-parent columns start at the duplicate.
An optimum already reached at the start counts immediately. Columns
prefixed `initial_` include a single prior duplication proposal.
The JSON digest covers the exact rational probabilities before rounding.
A finite probability of first arrival gives no eventual fixation time.

```sh
m=examples.research.duet.autopilot.lifetime.d2.duplicate
python3 -BS -m "$m.run"
python3 -BS -m unittest "$m.test_duplicate"
```
