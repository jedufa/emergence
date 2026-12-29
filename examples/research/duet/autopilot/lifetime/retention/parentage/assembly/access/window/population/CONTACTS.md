# The components were common but seldom met

[Design](ENCOUNTERS.md) · [Results](encounters.json) · [Spatial question](local/PLAN.md)

The longest absence lasted 7,686 ticks. In those ticks 23,625 children
were born. Exactly **four** parent pairs could supply the missing
combination. Consider a tick with K births. Keep the 2K people who
actually had offspring, but match them uniformly at random within
the tick. Summing the resulting expectations gives **853.2** compatible
contacts. Both predictions of a deficit passed.

| Observation interval | Births | Observed | Uniform living pairs | Uniform actual parents | Keep parental sides |
|---|---:|---:|---:|---:|---:|
| Before first compatible contact | 18,057 | 0 | 576.5 | 490.5 | 424.0 |
| Full gap including return tick | 23,625 | 4 | 1,005.9 | 853.2 | 734.3 |
| Entire challenge | 43,746 | 290 | 2,067.0 | 1,761.2 | 1,556.6 |

These intervals overlap. The gap was selected for its length after
observing all outcomes. Looking at the whole population history
avoids stopping the count at the return. The same components were
still less likely to meet in the actual record than in the two
counts that preserved the actual set of parents. Keeping recorded
sides means holding the first parental slot fixed and permuting the
second slots within the same tick.

Across all 436 new unequal-strand returns, 227 had fewer compatible
contacts than expected among actual parents. Of the 115 absences of
at least 305 ticks this applied to 97. The sum of observed
contacts was 1,008 versus 7,541.0 across all gaps. One contact
can be counted for multiple pairings. This is a descriptive comparison
on a fixed record with related events. It does not isolate a cause.

## Counting

For two carrier sets with sizes A and B sharing I people, the number
of compatible unordered pairs of different individuals is
AB − I − I(I−1)/2. Subtract the self pairs, then the duplicate
orientations. Divide by the number of unordered pairs in the relevant
set and multiply by K. For a side-preserving permutation, count valid
left-right pairs and divide by K. Every observed birth tick had
different parents across its K births. When K equals one, neither
rearrangement of actual parents can change the observed count.
The living set is the preceding completed boundary. Use the
[separate physical audit](local/PLAN.md) to study whether individuals
actually occupied neighboring sites when choosing a partner.

Use the [verified historical files](../README.md) from repository root.

```sh
m=examples.research.duet.autopilot.lifetime.retention.parentage.assembly.access.window.population
python3 -BS -m unittest "$m.test_encounters"
python3 -BS -m "$m.encounters" --work "$work" --observations "$observations"
```
