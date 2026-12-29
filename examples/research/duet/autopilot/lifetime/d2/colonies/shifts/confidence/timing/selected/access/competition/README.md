# A change to the second food helped a family persist

[Plan](PLAN.md) · [Isolated census](../README.md) ·
[Starting community](ledger/population.csv) · [All estimates](ledger/results.json)

**In 8,192 new futures, the marked family survived 464 times with
the one-bit change and 102 times without it.** These are repeated
futures of one real community. The intervention starts in a copy
of the cell that was present at the end of selection. The genotype
was selected from the earlier isolated census for this experiment.

The change at bit 90 lets an earlier success on food B sometimes
protect that preference against a loss. Bit 67 changes how a blank
affects earlier success on A. The double edit helps test whether
improving one response has the same value after damaging the other.

| Environment | Original | Change B response | Change blank response | Both changes |
|---|---:|---:|---:|---:|
| After, original environment | 102 | 464 | 8 | 109 |
| Between, transfer at the fork | 173 | 362 | 35 | 212 |

Every entry counts living families after 1,791 ticks out of 8,192
starts. In After, 431 matched futures favored bit 90 and 69 favored
the original. The remaining 7,692 tied. Family presence rose from
1.25% to 5.66%, an increase of 4.42 percentage points with a paired
approximate 95% interval from 3.89 to 4.95. The exact two-sided
sign probability was below 0.0001. Both halves favored the change,
246 versus 48 and 218 versus 54. The primary prediction passed.

## What changes the value of the mutation?

When the blank response was also changed, the benefit of bit 90
fell to 1.23 points in After. The difference in the two effects
was −3.19 points (−3.76 to −2.61). In Between the benefit started
at 2.31 points and the interaction was −0.15 (−0.75 to +0.45).
These secondary results concern one table in one community.

The original resident reached the altered address in 2,943 After
futures. The denominator includes all 8,192. An offspring can reach
it even if the resident never does. Birth, mutation, displacement
and competition continue. Thus the outcome includes transmission
and further variation. The two particular histories in the
[behavioral example](../README.md) do not exhaust the affected
choices. The replay cannot say how often the variant arises or
whether a typical population would keep it.

The four CSV parts contain all eight variants per future in ascending
ID order. Within each gate the variant indices follow the columns
above from zero. The exported B-loss site counts visits to that
transition address, including a nonpositive B outcome in a mutated
descendant. Both compiler paths reproduced every CSV byte.

## Could the same result appear without using that address?

A post-run check compared bit 90 on both backgrounds in both
ecologies. The two sides of each pair always agreed about whether
a family member ever read that address. In 18,512 of 32,768 pairs
neither side read it. Their recorded counters were identical apart
from the variant index. Of the 500 discordant primary futures, 126
had no visit by the initial resident on either side. Descendants
visited in every such case, with 109 wins and 17 losses for the
edited family. This diagnostic leaves the primary denominator intact.
