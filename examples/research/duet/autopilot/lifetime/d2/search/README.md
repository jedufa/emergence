# Search finds solutions that depend on the exact delay

[Plan](PLAN.md) · [Solver](solver.cpp) · [Starts](trials.tsv) ·
[Independent playback](run.py) · [Results and complete solutions](results.json)

**Directed single edits succeeded on ordered cues.** They yielded 24
successful restarts from 22 starting indices, with 23 distinct designs
and 23 distinct final sign patterns. None of the three methods found a
solution on repeated-level cues. This result is conditional on access
to both cues as sequential scalar readings and a fixed zero action
background. It does not show that a native individual can sample them.

| Family | Search | Hidden circuits tried | Successful restarts /64 |
|---|---|---:|---:|
| Level | Redraw | 2,097,152 | 0 |
| Level | Opposed signs | 2,097,152 | 0 |
| Level | Oriented pairs | 2,097,152 | 0 |
| Order | Redraw | 2,097,152 | 0 |
| Order | Opposed signs | 1,852,770 | 13 |
| Order | Oriented pairs | 1,913,396 | 11 |

Success means 16 unique correct wins. Both methods making single
edits use the correct labels to score the representation. All methods
get an exact oracle over 117,649 constrained motor choices. They
share each starting circuit within a family. A restart takes at
most 32,768 proposals including the start. Neutral edits are allowed.
Counts include repeated proposals. The methods do not sample W32
mutation rates or selection. No construction is passed to the solver.

## Transfer without changing weights

Of 24 successes, only **one** passed at both neighboring delays 5 and 8.
A one-unit change in cue levels to 23/73 preserved just one result.
The smaller 30/66 span preserved none. Changing the feedback pair to
13/83 preserved 19. Changing to 18/78 preserved one. All these counts
require all questions at both training delays.

Replacing one neutral reading with 36 or 60 gave 26 disturbance
locations and values across the two delays. The unaffected delay
still passes. Thirteen solutions failed on every change and the best
withstood six. No solution passed after resetting before the query
or removing the diagonal. These are imposed histories and stringent
all-or-nothing counts. Even an impressive score here could come from
dependence on one pulse sequence.

## Reproduction

Run `python3 -BS -m examples.research.duet.autopilot.lifetime.d2.search.run`
from the repository root to decode all winners into physical strands,
check the existing dense calculation and reproduce all probes. Add
`--repeat` for the whole C++17 search. The original optimized build
and a separate portable build gave identical records for every start.

Each line in the tab-separated file is the family index, start index,
method index, proposals, motor code or −1 on failure, candidate
links and best rank. The links use 0/1/2 for −1/0/+1, one row at a
time, sensor then links through the diagonal. A motor code is base
seven, first row least significant, with offset three. An oriented
vector multiplies each final sign by +1 for gather or −1 for rest.
A zero or two opposite oriented vectors make a positive strict margin
impossible. The oracle intersects the legal readout masks for all
remaining constraints. This pruning cannot discard a legal solution
in the declared class.
