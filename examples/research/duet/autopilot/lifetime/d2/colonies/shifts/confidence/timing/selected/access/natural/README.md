# Did the stronger behavior appear naturally?

**Twice, through a different mutation.** In After pool 13000136 two
newborns had precisely the behavior of the [bit 90 copy](../README.md).
They arose before the first birth with the source behavior. Both were
displaced while still carrying energy. Neither produced offspring.
This is a post hoc replay of one community, with 688,441 births after
the split. Ticks below start at that split.

## Exact tables and equivalent behavior

Neither exact table was present in the starting population. The
[exact-table log](births.csv) has one entry. At tick 262120, birth
688379 acquired the endpoint source table by bit 159. This changes
the destination for a gain on a blank in row 7. A blank can never pay.
The newborn lived to the endpoint 24 ticks later without reproducing.
The exact bit 90 neighbor never appeared.

The functional census compares every birth to both reference tables.
Starting in row zero, pair reachable rows. Require identical action
masks for A, blank and B. Follow the nonpositive destination for every
cue, including refusals. Also follow the positive destination for each
signed cue that both voluntarily gather. Continue until every reachable
pair has been checked or a mask differs. This criterion covers arbitrary
sequences of such inputs, even beyond one finite lifetime. It concerns
their decisions from birth, without requiring identical row numbers,
mutation neighborhoods or fitness of descendants.

| Tick | Birth | Behavior | Parent | Edit | Fate |
| ---: | ---: | --- | ---: | ---: | --- |
| 254687 | 668711 | Neighbor | 668170 | 109 | Displaced after 45 ticks with 63 energy |
| 257217 | 675435 | Neighbor | 675354 | 109 | Displaced after 16 ticks with 119 energy |
| 261132 | 685812 | First source | 685208 | 109 | Displaced after 253 ticks with 101 energy |

Bit 109 changes the destination on a declined B in row 4, from 0 to 2.
The three different parental tables each lay outside both classes.
There were 70 source-equivalent births across 13 genotypes. Five
source-equivalent cells were alive at the end. For all 13 genotypes,
only flipping bit 90 gives the neighbor behavior in a single legal edit.
The source class produced 76 children. None switched into the neighbor
class. The reverse transition was also absent.

## Did the two carriers use the mutation?

The [61 recorded decisions](lives.csv) reveal a limit on the interpretation.
A second reader starts in row zero with each newborn's own parental
table and follows the recorded inputs. Both readers choose the same
actions and earn identical income on both observed lives.

In birth 668711, the mutation acts once, at tick 254700. Its destination
differs for that step and the next. Both alternatives decline the next
B. A blank removes the state distinction before any action differs.
Birth 675435 never visits the edited transition. The isolated expected
advantage cannot by itself explain whether a carrier will leave offspring.

## Inspect and reproduce

The [summary](summary.json) separates exact from functional counts.
The [transition log](transitions.csv) records each birth with either
a parent or a child in a reference behavior class. A proposed bit of
−1 means no proposal. The [fate log](fates.csv) tracks all children
born into either class. Birth IDs count children from the branch split.
Negative parent IDs denote split residents as minus one minus slot.
In the decision log, A is −1, blank is zero and B is 1. Energy and
state are measured before the action.

Run from the repository root with Python 3.10 or later and g++.

```sh
python3 -BS examples/research/duet/autopilot/lifetime/d2/colonies/shifts/confidence/timing/selected/access/natural/replay.py
```

The [reader](replay.py) adds observation only. Both simulation builds
must reproduce all nine original warmup and branch census lines and
give identical monitor output. A second implementation checks the
behavioral classification of every logged edge and the final histogram.
The default verifies all five files byte for byte. Add `--write` to
regenerate them.

See [replays of both births](../origin/README.md) for a direct
comparison with each parent on new futures.
