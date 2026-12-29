# Compatible donors outlasted the last living match by 185 ticks

**The [prediction](PLAN.md) failed.** In this one archived population,
the last living controller with the selected response disappeared at
completed tick 59,370. Two different living individuals could still
supply a passing pair of whole strands through tick 59,554. That
opportunity disappeared at tick 59,555 and never returned before the
endpoint at 72,000.

The [earlier diagnostic](../../PLAN.md) required two complete action
sequences on fixed inputs and unique winners at choice 305. A living
match already carried a passing controller. A possible donor pair
means that at least one of the four labelled choices from two different
living individuals would pass. We ignored distance, eligibility and
whether they had offspring. The [actual encounters](../PLAN.md) are
a separate, narrower question.

## When the two conditions held

All intervals include both endpoints. A boundary is the population
after the numbered tick has completed. Peaks give the first boundary
attaining the maximum.

| Count | Nonzero intervals | Entry at 57,600 | Peak | First permanently zero | Endpoint |
| --- | --- | ---: | --- | ---: | ---: |
| Living matches | 58,550–59,307 and 59,364–59,369 | 0 | 3 at 58,616 | 59,370 | 0 |
| Living with the exact focal pair | 58,550–59,307 and 59,364–59,369 | 0 | 3 at 58,616 | 59,370 | 0 |
| Possible donor pairs | 57,600–59,554 | 273 | 1,004 at 58,673 | 59,555 | 0 |
| Possible donors of the exact focal pair | 57,600–59,554 | 3 | 890 at 58,673 | 59,555 | 0 |

All six matching births carried the same unordered focal pair.
They occurred at 58,550, 58,570, 58,616, 58,911, 59,303 and 59,364.
No match was alive for the 56 boundaries from 59,308 through 59,363.
The final matching birth ended that gap. Donor access was continuous
throughout, including the gap. A temporary absence of the intact
controller therefore did not imply the components had been lost.

## Counting and verification

We tested all 582 distinct entry strands paired with themselves and
all 512 intact entry controllers. None passed. Including all combinations
from different entrants yielded 203 distinct passing sequence pairs.
The census retains distinct living holders even when they descend
from the same [physical slot](../ROOTS.md). A pair of people counts
once however many of their donations work. An individual cannot donate
both sides of a new assembly.

Two historical CPU builds matched their pinned sources before adding
the [observer](observe.hpp). Both reproduced the frame, parent, birth
clock and transmission checks. At each change of occupant the observer
checked the old and new identities against the death and birth events.
There were 43,771 deaths, 43,746 births and 34,793 cases of a slot
receiving a newborn on the same tick its previous occupant died.
Both builds produced the same private record.

The [forward count](census.py) updated sets of current holders. The
backward count started with the 487 published endpoint individuals
and counted possible donations by the multiplicity of each controller
type. Both agreed on every living identity and all four counts at
each of 14,401 boundaries. The [receipt](results.json) retains only
aggregate observations and digests.

This is one selected historical response. A match on the fixed inputs
does not show that an individual encountered them, acted on them or
benefited. Only the original historical actions entered the world.

## Reproduce

From repository root, reuse the private `work` directory from the
[ancestral reconstruction](../../README.md). The native step needs the
same historical CPU toolchain and a fresh private directory outside the
checkout. Reuse that directory for later arithmetic checks.

```sh
m=examples.research.duet.autopilot.lifetime.retention.parentage.assembly.access.window
python3 -BS -m unittest "$m.test_window"
observations=$(mktemp -d)
python3 -BS -m "$m.native" --work "$work" --observations "$observations"
python3 -BS -m "$m.run" --work "$work" --observations "$observations"
```

The last command checks the regenerated receipt byte for byte.
Append `--record FILE` with a fresh path to write a separate aggregate.
Keep both work directories private.
