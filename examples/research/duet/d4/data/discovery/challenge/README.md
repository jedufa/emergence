# Does moving quality expose a dependence on private history?

[All 655 challenge branches](challenges.csv) start from 78 entrants
from 41 discovery founders. No original outcome was overwritten.
All five historical frames matched in each intact replay. Mutation was
off during the challenge. Births, recombination and fees continued.

| Challenge | Existing / 18 | Slower renewal / 7 | Persistent / 27 | Both / 26 |
| --- | ---: | ---: | ---: | ---: |
| Intact replay | 0 | 0 | 27 | 26 |
| Substitute lag two for lag three | 0 | 0 | 27 | 26 |
| Reconstruct from six readings | 0 | 0 | 27 | 26 |
| Latest reading only | 0 | 0 | 27 | 26 |
| Silence private output | 0 | 0 | 27 | 26 |
| Move the field once by 16 columns | — | — | 27 | 26 |
| Advance by one patch every 64 ticks | — | — | 22 | 19 |
| Same, latest only | — | — | 18 | 17 |
| Advance by seven patches every 64 ticks | — | — | 21 | 16 |
| Same, latest only | — | — | 17 | 14 |

**Static survival was insensitive to silencing.** A survivor also
tolerated permanent displacement in every tested case. Under repeated
changes, truncation cost eight surviving worlds and rescued two on the
one-patch order. It cost seven and rescued one on the seven-patch order.
For example, combined 1140520023 survived both orders intact and died
after 2,368 and 1,552 ticks with truncation. Combined 1140295278 died
at 3,857 intact on the first order and survived with truncation.

These are 36 distinct founders with persistent-quality entrants.
For each founder, average the intact minus truncated survival indicator
over both orders and each eligible ecology. Then give each founder
equal weight. Eight favor intact, two favor truncation and 26 tie. The
mean is +9.03 percentage points. A two-sided sign test on the ten
non-ties gives p = 0.1094 before any adjustment. Counting time alive
gives nine founders longer and ten shorter with intact history.
This exploratory difference needs a fresh test.

The two schedules visit the same layouts for the same planned duration.
Jump distance, temporal correlation and realized risk differ. Median
pre-movement hazard fractions across the 53 worlds were 6.33% static,
24.96% and 26.07% in the two moving orders. Death can shorten exposure.
The latest-only intervention reconstructs the private score from zero at
each decision. With a positive energy reading, the sign then reflects
the inherited input weight. Ordinary observations and physical fees
remain available. This can change motor biases as well as history use.
Population outcomes alone cannot identify individual adaptation.

## Autopilot check

The paired baseline comparator [missed](../review.json) combined
1140624904, which ended with 489 occupants. With the next assigned
quality field it died at tick 556. The blind comparison 1140759751
ended with 431 on its own field and 512 on the alternate. A different
opening geography can reverse the selected example. The blind case
retained survival. Neither is an independent replication.

[Alternate fields](alternate.csv) · [Audit](audit.json) ·
[Build](receipt.json) · [Run cost](elapsed.json) ·
[Corrected control](../../pilot/challenge/README.md)
