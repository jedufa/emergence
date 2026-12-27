# A delayed response can spread while the population produces fewer parents

At 12.5% marginal spoilage, the three-weight controller started in 16 of 256 W32 founders and became a majority of inherited circuit chromosomes in **80 of 80 worlds**. In the very same comparisons, every world produced fewer new breeding individuals than its inert-marker counterpart. The distinction matters for this project. A trait that spreads within a population can reduce the population count used to rank simulation outcomes.

We supplied the controller and disabled all new mutation. The result concerns selection on an existing variant. It leaves open how often mutation creates such a variant and how the outcome would change against other residents. See the [work plan](PLAN.md) and [implementation and data guide](README.md).

## Competition with viable residents

We ran 80 paired origins for 1,800 ticks. The two-unit network sees a new local sign every tick, and a negative sign indicates a one-in-four risk of spoilage two ticks later. Each site loses up to one extra unit of waste per tick. All worlds in this environment ended at the 512-agent cap, so extinction cannot explain changes in relative frequency. Every originally introduced individual had died by tick 512.

The following comparisons start with 32 marked copies, or 6.25% of founder chromosomes. Every nonblank founder carries two copies. The same 16 founders receive the intervention within each origin. A marked founder earns a parent credit for each child, including a separate credit to each parent if both are marked. Breeding children are distinct trial-born individuals that became parents by the observation.

| Marked chromosome | Mean final frequency | Mean copies | Worlds above 50% | Parent credits per marked founder | Mean breeding children |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inert tag | 5.38% | 55.1 | 0 | 3.92 | 8,386 |
| Minimal, feedback cut | 5.38% | 55.1 | 0 | 3.92 | 8,386 |
| Minimal, unrelated signs | 20.23% | 207.2 | 4 | 4.29 | 8,309 |
| Most recent sign | 15.34% | 157.1 | 0 | 4.38 | 8,334 |
| Minimal, two-tick sign | 83.05% | 850.4 | 80 | 4.87 | 7,878 |
| First donor | 83.05% | 850.4 | 80 | 4.87 | 7,878 |
| Second donor | 72.21% | 739.4 | 80 | 5.01 | 7,441 |

The marked founders with the minimal response earned more credits than the same founders with the inert tag in 77 of 80 origins, averaging 0.95 extra children per founder. Yet mean population-wide breeding children fell by 507.5, with a decrease in every pair. These are different cohorts. Direct founder reproduction and later population turnover can move in opposite directions. Across the same two arms, the pooled share of nonempty gathers that cost energy fell from 12.50% to 5.06%. Mean cumulative net food intake before upkeep rose from 372,932 to 482,725 units per world. These counts leave the cause of the slower reproductive turnover unresolved.

Even unrelated signs increased marker share on average. Changing the pattern of gathering and resting can matter in its own right. The increment associated with predictive timing is more convincing against the two active controls. The minimal chromosome beat each in final frequency in all 80 pairs.

## Rarity and rescue

Single-copy introductions often vanished. With one heterozygote, minimal persisted in 23 of 80 viable populations and exceeded 50% in seven. The tag persisted in five and never reached a majority. The median final share was zero for both. With one homozygote, minimal persisted in 38 and reached a majority in 18, versus eight and zero for the tag. Starting copy count and founder genotype change together in this comparison.

The second environment used 50% marginal spoilage and ordinary waste removal. All neutral worlds collapsed, so survival here measures ecological rescue. Both exposure and cleanup changed. Each survival count below is out of 80, including extinctions.

| Starting copies | Marked founders | Minimal mean share in viable environment | Hard environment, minimal surviving | Hard environment, second donor surviving |
| ---: | --- | ---: | ---: | ---: |
| 1 | 1 heterozygote | 11.17% | 0 | 5 |
| 2 | 1 homozygote | 21.61% | 4 | 13 |
| 32 | 16 homozygotes | 83.05% | 62 | 71 |
| 256 | 128 homozygotes | 97.63% | 80 | 70 |
| 512 | 256 homozygotes | 100% | 78 | 75 |

The unrelated, recent-sign and feedback-cut worlds all died at every dose in the hard environment. At 32 copies, all 62 surviving minimal populations had fixed the marked chromosome. At this dose the second donor rescued more worlds but ended with fewer breeding children on average, 5,589 against 5,734. The relative ordering changed with dose. These observations do not identify an optimal dose or establish indefinite survival.

## What the two evolved donors show

The prior [wiring census](../RESULTS.md) yielded 291 occurrences of the first strictly correct homozygote from origin 450247305 and 200 of the second from 450243251. These are the two most abundant strict homozygotes under the positive-good convention. Neither was chosen by its performance here.

The first donor and minimal matched on every recorded counter across all 800 paired trajectories and three observation times. The [score calculation](README.md#why-the-first-donor-can-match-the-minimal-response) explains why. The donor uses opposite internal signs, and additional motor weights never overcome the native margin. This equivalence depends on the frozen background.

The second donor changes its response strength with the intervening sign. At 32 copies in viable residents, it led at tick 512 by 24.21% to 18.98% mean frequency. Minimal led at tick 1,800 by 83.05% to 72.21%. They were tested separately against the same resident population. A direct contest between these variants remains untested.

## Paired contrasts and reproducibility

Each difference subtracts the named control from minimal. Intervals use the [planned](PLAN.md) nine-comparison family and 20,000 resamples of whole origins, with two-sided 95% Bonferroni percentile bounds. Values are percentage points. The all-tie interval reflects observed identical outcomes. Sparse single-founder outcomes warrant particular caution.

| Endpoint and control | Mean difference | Family interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Viable frequency, 32 copies vs tag | +77.67 | +74.55 to +80.41 | 80 / 0 / 0 |
| Same vs unrelated signs | +62.82 | +57.45 to +67.60 | 80 / 0 / 0 |
| Same vs recent sign | +67.71 | +64.14 to +71.17 | 80 / 0 / 0 |
| Same vs first donor | 0 | 0 to 0 | 0 / 80 / 0 |
| Same vs second donor | +10.84 | +7.77 to +13.75 | 67 / 1 / 12 |
| Viable frequency, 1 copy vs tag | +11.11 | +5.11 to +17.99 | 23 / 55 / 2 |
| Viable frequency, 2 copies vs tag | +21.40 | +13.60 to +29.90 | 38 / 42 / 0 |
| Hard survival, 32 copies vs tag | +77.50 | +63.75 to +88.75 | 62 / 18 / 0 |
| Hard survival, 512 copies vs tag | +97.50 | +91.25 to +100 | 78 / 2 / 0 |

All 5,600 trajectories and 16,800 observation rows passed the checks on panel identity, time, neutral transmission, extinction and counts. The three automated tests passed. The CPU run used g++ 14.2.0, Python 3.14.11 and NumPy 2.3.5. The raw panel is kept outside the repository. Its SHA-256 is `876e22d9fbae409d0db58aa0a5f51cca9e22ba8c8a9f4431e8e237eaba8cdbfa`.

A useful follow-up would introduce the two donor chromosomes into each other's resident populations, track heterozygous behavior and reverse the sign convention on fresh origins. That would separate competition against unresponsive residents from competition between two working solutions.
