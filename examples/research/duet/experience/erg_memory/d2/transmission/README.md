# What made the larger difference to survival time?

29 December 2026 · [Plan](PLAN.md) · [Results](results.json) · [Earlier schedule](../README.md)

Replacing the third reading with a second copy of the preceding one
cost much more time than exchanging parts at birth. **The smallest
ratio was 8.92 to one** across all 12 predeclared comparisons. Each
growth mode saw some groups benefit from exchange and others lose.
Both effects are net totals. They can conceal large opposing changes
within a population.

These are disjoint groups of 2,048 positions in the **same 8,192
assignment schedule** used earlier. Prefixes include overlapping
assignments. This is a new breakdown of known totals, with new
paired measurements at the two middle boundaries. Each difference
is against ordinary inheritance with unaltered history. The tests
are on a native population architecture with controller growth,
separate from the [four-state experiment](../../../../autopilot/lifetime/d2/colonies/shifts/README.md).

## Results

Extra challenge ticks per scheduled origin after row exchange at
birth, compared with ordinary inheritance. A negative value means
exchange shortened the average time.

| Growth | First quarter | Second | Third | Last | Overall | Ordinary minus older reading replaced |
|---|---:|---:|---:|---:|---:|---:|
| Blank | −12.11 | −19.33 | −1.24 | +3.81 | −7.22 | +204.21 |
| Copy | −10.73 | −5.40 | +10.77 | +13.48 | +2.03 | +278.11 |
| Fresh signs | +2.32 | −2.42 | +5.99 | −24.68 | −4.70 | +207.38 |

The final column is the separate intervention on readings. The
fivefold test compares like quarters within each row. The narrowest
margin was the second quarter with a blank row, 352,991 versus
39,583 ticks in absolute value. All three planned predictions held.
Every growth mode had some quarter with survivors unique to each
arm. No quarter had strictly opposed duration and survivor-count
differences. Changes in time with tied survivor counts did occur.

| Growth | Entered | Both survived | Ordinary only | Exchange only | Neither |
|---|---:|---:|---:|---:|---:|
| Blank | 1,842 | 111 | 10 | 6 | 1,715 |
| Copy | 1,841 | 151 | 13 | 13 | 1,664 |
| Fresh signs | 1,839 | 111 | 10 | 9 | 1,709 |

For copy, both conditions yielded 164 survivors but switched 26
outcomes. For each growth mode the bounds for the duration change
among double deaths include zero. Net effects cannot determine
whether exchange generally hurts or helps those particular pairs.
There is no individual learning inference here.

## Execution

Six serial ERG panels yielded 61,440 assignments in 480 batches,
855,773,843 logical ticks and 440,863,782 physical ticks. The host
reported 1,213.49 active seconds and 1,473 reported seconds summed
over those panels, about 363,303 physical ticks per active second.
All six passed completion, receipt and downloaded summary checks,
with zero reported failed simulation attempts. Monitoring the fifth
panel encountered HTTP 503. Reconnecting to the same job showed
10,240 of 12,288 rows and then a verified finish. No second submission.
The shared host retained admission and owner priority.

Run python3 -BS -m examples.research.duet.experience.erg_memory.d2.transmission.report
from the repository root and compare the output to [results](results.json).
The [plans](plans) and [sanitized records](data) suffice to reconstruct
the contrasts. The optional exports argument additionally checks the
original private receipts. No credentials or private identifiers are
needed to reproduce the public analysis.
