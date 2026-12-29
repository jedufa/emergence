# Both initial preferences lead to the same learning rule

[Signed search](../gates/README.md) · [Local test](signature.py) ·
[Independent probability calculation](transfers.cpp) · [Results](results.json)

This **post hoc** audit asks how often the original edit process
found the rule in either orientation. From zero weights with one in
eight neutral edits accepted, **65.71%** of probability mass after
4,096 proposals uses the rule and preserves state across blanks.
The original **30.25%** counts just the orientation with the highest
training return. Both numbers use exactly the same selection scores.
The broader outcome was defined after seeing the search.

## Identify behavior before comparing scores

Start at h = −1. Let s be the initially preferred cue sign, either
positive or negative. In state h the preferred sign is −sh. Check
every locally possible case for both states.

* Gather on the preferred cue. Keep h after a gain and reverse h
  after a loss.
* Rest on the opposite cue and keep h. Rest on a blank and classify
  the resulting update separately.
* Ignore gain entries on rests. Energy cannot rise there.

Across all 177,147 circuits, exactly 90 pass these tests. On this
training ledger those same 90, and only those, earned positive net.
The classifier sees only action and update bits. The correspondence
to positive energy is checked afterward.

| Blank update | Next h from −1, +1 | Circuits per orientation | Train, s positive | Train, s negative |
|---|---|---:|---:|---:|
| Keep | −1, +1 | 16 | +1,981 | +1,966 |
| Toggle | +1, −1 | 13 | +1,435 | +1,420 |
| Force minus | −1, −1 | 8 | +1,440 | +1,415 |
| Force plus | +1, +1 | 8 | +1,430 | +1,425 |

The two simplest keepers use action and update scores (−hx, −xg)
and (+hx, +xg), respectively. A zero action score rests and a zero
update score keeps h. Here g is +1 if the chosen action raised
energy and −1 otherwise. Neither rule sees the true mapping.

## Why the higher score changes sides

Pairs balance which scent pays, but they share an ordered cue stream.
That need not balance the cost of starting with either preference.
Both keepers made 80 bad gathers in training. Starting positive missed
68 good gathers versus 71 for negative. Each miss costs five,
giving the positive start a 15-unit advantage. In the previous
12-blank comparison both made 640 bad gathers. Starting positive
missed 693 good gathers versus 669 for negative, reversing the
ordering by 120 units. No transfer score was used in selection.

| Rule | One blank per pause | Twelve blanks per pause |
|---|---:|---:|
| Positive start, keep | +18,935 | +10,487 |
| Positive start, toggle | +9,809 | +10,487 |
| Negative start, keep | +19,055 | +10,607 |
| Negative start, toggle | +9,929 | +10,607 |

Twelve toggles restore the original state. A single blank exposes
the difference. A score at an even delay alone cannot establish
that the state stayed fixed. These two delays reuse the same
[previous transfer offers](../ternary/README.md).

## Probability after 4,096 proposals

| Start and acceptance of ties | Keep, positive start | Keep, negative start | Keep, either | All four updates |
|---|---:|---:|---:|---:|
| Zero, one in eight | 30.25% | 35.46% | 65.71% | 66.21% |
| Zero, all | 27.17% | 34.58% | 61.75% | 62.47% |
| Uniform, all | 23.28% | 32.61% | 55.89% | 56.69% |

Each entry is unconditional. The last column also includes toggles
and both constant updates. Rounded entries may not sum exactly.
Among the 184 directed nondecreasing single edits from matching
circuits, none changes orientation and none leaves a keep group
once reached. Thus the keep columns also give the probability of
having reached those groups by this horizon. Six of 22 first edits
from zero lower training net and the other 16 tie. Strict selection
or the original wiring price leaves the process at zero weights.

The replay uses the original signed tables and ledger. A separate
solver visits each undirected edge once per step. On an improvement
it moves 1/22 of the lower endpoint's mass uphill. On a tie it
transfers the signed mass difference times the neutral acceptance
probability divided by 22. Rejected proposals stay put. Computation
uses double precision. It checks the original probabilities, mean
return and mean term count at each saved horizon. From blank the only
two-step routes to a match enable the update first and the matching
action second. Each has probability equal to neutral acceptance
divided by 484.

Run `python3 -BS -m examples.research.duet.autopilot.lifetime.d2.mirror.run`
with C++17 for full replay and
`python3 -BS -m unittest examples.research.duet.autopilot.lifetime.d2.mirror.test_mirror`
for the short tests. These are probabilities in a finite artificial
edit process. They do not measure evolutionary origins in W32.
