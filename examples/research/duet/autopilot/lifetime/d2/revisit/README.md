# A fixed retry interval is useful until the pace changes

[Plan](PLAN.md) · [Frozen choices](selected.json) · [Energy and events](results.json) ·
[Changing the interval](../patience/PLAN.md)

The best four-state machine gathered initially and after a gain.
After a loss it **declined three appearances of that same symbol,
then tried again**. This rule reproduced every selected action on
every test. A fifth local state gave no improvement. The task
supplies a separate register for each of four symbols, so even the
two-state version has more storage than the two-bit routing test.
No decision is given a cue pairing or a timer.

| States per symbol | Specifications | Best training net | Ties | Selected behavior |
|---|---:|---:|---:|---|
| 1 | 2 | −2,560 | 1 | Always rest |
| 2 | 36 | −1,246 | 1 | Give up after the first loss |
| 3 | 1,728 | −370 | 2 | Rest initially, skip two after loss |
| 4 | 160,000 | +480 | 6 | Skip three after loss |
| 5 | 24,300,000 | +480 | 864 | Skip three after loss |

The four-state ties permute the three refusal states. Of the 864
five-state ties, 720 add a completely unreachable state to a
retry-three machine. The other 144 use a second equivalent gather
state. The [test](test_revisit.py) counts these encodings and checks
the minimum code. No tied optimum offers a different learned response.

## Transfer and failure

Each change from bad to good, counted in a symbol's own visits,
creates one opportunity to reacquire. Count a recovery only when a
gather occurs before that good interval ends. A missed interval stays
in the denominator. The mean return of a fixed delay is compared
afterward with the best of delays one through four **within each
test**. That is a hindsight reference, not a preselected controller.

| Test | Turns | Retry three | Give up | Best delay and net | Reacquired / changes |
|---|---:|---:|---:|---:|---:|
| Balanced packets | 49,152 | +30,720 | −22,528 | 3, +30,720 | 2,048 / 2,048 |
| Irregular interleaving | 49,152 | +7,286 | −23,558 | 4, +9,444 | 2,038 / 2,048 |
| Alternating blocks | 49,152 | +30,720 | −22,528 | 3, +30,720 | 2,048 / 2,048 |
| Second-feature pairs | 49,152 | +30,720 | −22,528 | 3, +30,720 | 2,048 / 2,048 |
| Parity pairs | 49,152 | +30,720 | −22,528 | 3, +30,720 | 2,048 / 2,048 |
| Slow independent changes | 196,608 | +75,976 | −67,080 | 4, +99,096 | 4,096 / 4,096 |
| Fast independent changes | 196,608 | −53,648 | −174,080 | 3, −53,648 | 17,192 / 18,400 |
| Stationary | 196,608 | +122,880 | +280,576 | 4, +151,552 | No changes |

Four rows with identical outcomes collapse to a single local test.
Each symbol has eight visits per phase. Two symbols follow good,
bad, good and two the opposite. Sampling every fourth appearance
through a bad run aligns perfectly with eight visits. The totals
are mechanically +42 or −12 per symbol, hence +60 per tape.
These rows show invariance to pairing and order, not independent
successes in learning a new timing rule.

The slow regime breaks that alignment. Only 1,016 of 4,096 newly
good periods are sampled immediately. The others wait one to three
more visits. Retry four beats the selected policy in 60 of 64 groups
of starting masks. In fast changes the selected policy beats giving
up but still loses energy. In stationary tests the permanent cutoff
wins. The 64 stationary schedules change interleaving without changing
this local comparison. Under the slow regime masking gain takes the
selected net to −245,760 and sharing one state across four symbols
takes it to −258,374. These interventions show that access to the
consequences and the right state matters in this ledger.

No special sampling reward or concept of curiosity is needed for a
periodic retry to pay. This demonstration does not distinguish an
intentional information purchase from a clock. It does not show
life in W32 discovering the same behavior.

## Reproduce

From the repository root run
`python3 -BS -m examples.research.duet.autopilot.lifetime.d2.revisit.select`
for the C++17 search. It separates the four local streams only for
fitting. A chronological scalar reader checks every winner. The
sibling module `revisit.run` recomputes transfer in chronological
order, including the paired schedule-group comparisons, action
counts and complete recovery delay histograms. Two compiler builds
matched winners, counts, ties and aggregate score checksums.
