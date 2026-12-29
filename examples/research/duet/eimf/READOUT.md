# Does more private information reach the winning action?

**Normalized magnitude exposed more differences in private scores and
fewer differences in winners.** In 13,860 paired comparisons it gained
520 score differences relative to sign and lost 75. At the decision it
gained 15 winner differences and lost 177. None of the five alternatives
including the original sign rule achieved the whole threshold response.

## What changed?

The [conditional threshold reader](THRESHOLD.md) supplies 126 CPU entrants,
each with 11 lags, two energy substitutions per lag and five recorded
stock contexts. A pair compares two histories at the same present,
separately scored at scents −16, 0 and +16. The present policy, private
updates, self-links, motor coefficients and native tie order are fixed.
All seven actions compete. Repeated comparisons reuse individuals and
private states. The substituted histories may be physically impossible.

The [previous normalized-magnitude rule](../autopilot/lifetime/readout/PLAN.md)
was studied in a separate late census. This exploratory comparison uses
the entry panel and leaves that census and its analysis unchanged.
For each private row value h in [−1023, 1023], apply

    scalar = g × sign(h) + truncate((96 − g) × h / 1023)

Truncation goes toward zero. We use g of 96 for sign, 64 and 32 for
the mixtures, and 0 for normalized magnitude. The fifth method uses
96 × h / 1023 exactly. It multiplies all scores, including the basal
policy contributions, by 1023 for integer comparisons. Every method
has a peak scalar magnitude of 96. Typical amplitudes and score margins
can change substantially. Each method applies globally without access
to the task label, payoff, action identity or candidate performance.

## Where do the differences disappear?

Each column requires the preceding one. A winner change at any scent
counts. The middle must exchange rest and gather. A joint case must
also retain opposing rest and gather choices in the same orientation
at the two extremes in both histories.

| Readout | Hidden state | Row scalar | Motor score | Winner | Middle | Joint |
|---|---:|---:|---:|---:|---:|---:|
| Sign | 2,010 | 620 | 590 | 206 | 32 | 0 |
| Sign 64, magnitude 32 | 2,010 | 1,145 | 1,070 | 158 | 22 | 0 |
| Sign 32, magnitude 64 | 2,010 | 1,295 | 1,220 | 108 | 11 | 0 |
| Truncated magnitude | 2,010 | 1,110 | 1,035 | 44 | 1 | 0 |
| Exact magnitude | 2,010 | 2,010 | 1,870 | 45 | 1 | 0 |

Those 2,010 state differences occurred in 37 entrants. Sign produced
a winner difference for ten, the mixtures for ten and eleven,
truncated magnitude for seven and exact magnitude for eight. Removing
truncation preserves 835 more score differences in aggregate and
adds only one winner difference in aggregate.

Competition explains part of the loss. With truncated magnitude, 570
pairs changed the gather minus rest score contrast. In 12 of these,
the middle contrast crossed the rest-favoring tie boundary. Only one
exchange survived competition from the other five actions. Across all
five methods, even a comparison restricted to the gather and rest
inequalities yielded zero joint cases. Changing the competing actions
alone could not repair the missing anchors in these histories.

## One new exchange

Both pure magnitude rules found the same new middle exchange and lost
all 32 sign exchanges. At seed 1783647343, UID 166820, stock 64, the wide
intervention replaced the oldest of 11 inputs with 16 or 128. Under sign
both copies rested at every scent. With truncated magnitude the first
history had gather minus rest contrasts −9, +7, +23 and chose rest,
gather, gather. The second had −129, −113, −97 and rested three times.
The high-scent anchor failed in the second copy.

For D2 and D3, the next useful comparison would separate the size of
the private contribution from its sensitivity to magnitude, then check
whether accessible histories give useful actions under matched costs.
This exercise measures neither adaptive benefit nor lifetime learning.

## Inspect the reduction

```sh
python3 -BS -m examples.research.duet.eimf readout
```

With `--json`, inspect `payload.methods`. Each method records counts,
per-origin results, sequential losses and paired gains, losses and
retentions against sign. `different_from_sign` counts pairs where any
of the six choices differs from the original policy. `cases` captures
all seven-action middle exchanges and all candidate binary joint cases.
Multiply each basal score by the method denominator before adding the
stored offset numerator. The sign reference always has denominator one.
The reader reconstructs the hidden magnitudes from the archived prefix
and checks every intact pair against the sign reader. No simulation or
native build is involved.
