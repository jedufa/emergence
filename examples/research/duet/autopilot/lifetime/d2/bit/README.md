# A change in decision rule can pay for itself

[Plan](PLAN.md) · [Frozen choices](selected.json) · [Exact landscape](scores.csv) ·
[Counts](results.json) · [Physical test](../physical/PLAN.md)

The best table earned **+2,470** on 2,280 training turns. The best
additive action table, with all the same transitions available, lost
844. The objective was net energy. No part of selection used a correct
choice count. This ledger gives an agent a binary cue, one state bit
and access to whether its own energy rose. It supplies the choice of
gather versus rest and two complementary food types. Death and health
are absent. There is no charge for the lookups beyond a common one
unit of upkeep. All exploratory losses count.

## What was selected

The winner starts gathering on positive cues. **After a gather that
fails to increase its energy it exchanges the two preferences.**
A rest leaves its mapping unchanged. All four best encodings agree
on every reachable transition. Their two free bits specify what
would happen on an impossible energy gain while resting. The rule
coincides with the earlier [handwritten control](../../reference/README.md).
The new finding is that searching all tables using only return
recovers that rule and measures alternatives and routes into it.

An even smaller implementation stores the previous positive-cue bit
XOR the previous gain bit. The choice is that stored bit XOR the current
cue. It needs no explicit action input or access to the prior state
in the update. These readings determine the next preference. They need
not reveal the actual mapping. For example, resting at a given cue
leaves the same energy loss under either polarity. This is a one-step solution despite behavior that looks
persistent. It cannot establish long-term memory or changed synapses.

| Allowed rules | Encodings | Highest energy | Ties |
|---|---:|---:|---:|
| Full | 4,096 | +2,470 | 4 |
| Additive action | 3,584 | −844 | 2 |
| Update ignores gain | 256 | −2,280 | 28 |
| Update ignores cue | 256 | −1,315 | 1 |
| Update ignores prior state | 256 | +2,470 | 1 |
| Action ignores state | 1,024 | −2,280 | 256 |
| Action ignores cue | 1,024 | −2,280 | 320 |

The additive comparator has the best of 14 possible linear-threshold
tables on the two binary inputs, with an unrestricted nonlinear update.
Only the two exclusive-or orientations are excluded. This comparison
isolates the availability of a cue-dependent reversal in this binary
class. The ordinary seven-action controller has other routes.

## Does it transfer?

Each row is 128 schedule pairs. The two lifetimes in each pair receive
the same cues and opposite polarities. Counts are choices consistent
with the underlying mapping, even if an individual harvest was flipped.
In the shuffled row the nominal mapping is uninformative. Net means
total energy change from the same ledger in each column. The last
column counts pairs on which full earned more than additive.

| Test | Turns | Full correct | Additive correct | Full net | Additive net | Pairs won |
|---|---:|---:|---:|---:|---:|---:|
| Independent | 21,952 | 20,664 | 15,927 | +25,208 | −8,745 | 128 |
| Repeated cues | 21,438 | 18,779 | 14,846 | +17,624 | −12,315 | 128 |
| 10% flipped | 22,868 | 19,495 | 15,392 | +4,019 | −20,468 | 128 |
| 25% flipped | 21,088 | 15,004 | 12,730 | −19,196 | −29,712 | 122 |
| Nine masked updates per phase | 24,682 | 19,637 | 16,245 | +6,794 | −19,724 | 128 |
| Shuffled food | 22,196 | 11,317 | 11,090 | −33,985 | −37,844 | 99 |

These are changes in timing and reliability within one binary rule
family. At 25% flips even an agent told the underlying mapping, with
no access to future flips, would break even in expectation. Half its
offers yield an expected +3 intake, with a unit activity charge and
one unit of upkeep on every turn. Beating additive still loses energy.

## Can one-bit edits get there?

From 3,064 of 4,096 encodings some strictly uphill route reaches the
top. Accepting equal scores raises that count to 3,814. Choosing each
improving neighbor uniformly and stopping at a local maximum succeeds
with probability 25.95% from a uniformly drawn code. We calculated
absorption probabilities exactly on the directed graph and rounded
only for display. Only 238 starts guarantee success. These frequencies
depend on the encoding, policy class, energy ledger and schedule.

The blank controller has no improving neighbor. One shortest route
takes a neutral step, then four improvements. After the first edit,
a positive cue can set the private bit to one while the controller
still rests on every cue. The new state matters after the next edit.

| Action | Update | Training net |
|---:|---:|---:|
| 0 | 0 | −2,280 |
| 0 | 4 | −2,280 |
| 2 | 4 | −2,246 |
| 6 | 4 | −1,215 |
| 6 | 68 | −367 |
| 6 | 100 | +2,470 |

These are artificial table bits, not loci in the living W32 genome.
There was no natural evolution. Run from the repository root with
`python3 -BS -m examples.research.duet.autopilot.lifetime.d2.bit.analysis`.
This recomputes all rankings, reachability, probabilities and transfer
tests and compares both output files. The [tests](test_bit.py) check
the binary rule identities, labels, schedule pairing and path edges.
