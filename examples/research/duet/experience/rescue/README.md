# More early births can still end in extinction

**Spatial arrangement affected long-term breeding.** Scattering the same individuals at random cost 443 breeding children per original start compared with shifting their whole neighborhood together. Placing them on randomly selected adjacent sites in pairs recovered 505 relative to scattering. Deliberately matching opposite mating types on those same sites increased early births, but the long-term advantage of that extra step remains uncertain.

This [planned diagnostic](PLAN.md) revisited the [96 mutation-study origins](../erosion/README.md). At tick 1,800, 78 populations were still alive with both mutation streams active. Continuing mutation left 57 at tick 7,200. **All interventions here paused further mutation**, including the unchanged branch, which left 69 alive. This design examines the nine failures that remained after pausing. It does not test a durable fix under continuing mutation.

## Change one starting condition

Means include all 96 origins. The 18 already extinct at intervention contribute zero. A ready pair consists of adjacent opposite mating types both holding at least 60 energy. Early births cover the first 128 ticks. Breeders are distinct children born and then reproducing during the full 5,400 ticks. Recovered and lost count survival changes relative to the unchanged branch, which retained the population and environment at tick 1,800.

| Intervention | Ready pairs | Early births | Breeders | Survived | Recovered | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unchanged | 27.6 | 162.9 | 5,293 | 69 | 0 | 0 |
| Translate together | 27.6 | 190.7 | 5,461 | 72 | 3 | 0 |
| Scatter | 23.4 | 188.2 | 5,019 | 66 | 1 | 4 |
| Tiles, random assignment | 26.7 | 235.2 | 5,524 | 71 | 2 | 0 |
| Tiles, opposite types paired | 40.5 | 285.9 | 5,630 | 70 | 1 | 0 |
| Clear site damage | 27.6 | 197.6 | 5,392 | 70 | 1 | 0 |
| Restore initial site fields | 27.6 | 182.1 | 5,348 | 74 | 5 | 0 |
| Redistribute reserves equally | 148.6 | 207.2 | 5,298 | 71 | 2 | 0 |
| Add 30 energy per individual | 119.7 | 226.1 | 5,431 | 72 | 3 | 0 |
| Pair and clear | 40.5 | 297.5 | 5,566 | 69 | 0 | 0 |

Redistributing energy made **every living individual eligible** while keeping total reserves fixed. Mean ready pairs increased more than fivefold. The estimated change in breeding children was only +5, with a wide interval. Pairing and clearing yielded the most early births and exactly the same surviving origins as unchanged. A higher birth count shortly after intervention is a poor criterion for choosing an enduring strategy here.

## Planned paired contrasts

Differences subtract the second treatment from the first. Brackets give approximate 95% family-adjusted percentile limits across all 20 comparisons, using 20,000 common resamples of the 96 original source–host pairs. The survival column is in percentage points. All ten survival intervals include zero. Several have zero as an endpoint because only a few outcomes differed and those differences all had the same sign. Do not treat those intervals as proof of safety or of no effect.

| Contrast | Breeding children | Survival in points |
| --- | ---: | ---: |
| Translate − unchanged | +168 [−41, +426] | +3.1 [0, +9.4] |
| Scatter − translate | **−443 [−922, −70]** | −6.3 [−14.6, 0] |
| Tiles − scatter | **+505 [+162, +980]** | +5.2 [0, +12.5] |
| Paired − tiles | +106 [−73, +313] | −1.0 [−5.2, 0] |
| Clear − unchanged | +98 [−97, +323] | +1.0 [0, +5.2] |
| Initial sites − clear | −44 [−345, +300] | +4.2 [0, +11.5] |
| Redistribute − unchanged | +5 [−306, +287] | +2.1 [0, +7.3] |
| Supplement − unchanged | +138 [−42, +387] | +3.1 [0, +9.4] |
| Paired and clear − paired | −65 [−232, +87] | −1.0 [−5.2, 0] |
| Paired and clear − clear | +174 [−97, +466] | −1.0 [−5.2, 0] |

Scattering reduced breeders in 48 origins, raised them in 29 and tied in 19 relative to translating together. Tiles improved on scattering in 52, declined in 24 and tied in 20. Both spatial contrasts change where individuals sit relative to food, hazards, each other and empty birth sites. They cannot isolate the value of a particular neighbor. Only the paired-versus-tiles comparison holds the exact occupied sites fixed while changing the assignment of individuals.

## The nine remaining failures

The following splits describe the sample after observing survival. At intervention, the nine had a median population of **29**, versus **136.5** among the 12 saved by pausing mutation and **342** among the 57 already surviving continued mutation. Median eligible pairs were 3, 19.5 and 45 respectively. Median fractions eligible were close at 55%, 56% and 54%. The nine held a median of 78.8 energy per individual, compared with 75.0 and 73.7 in the other two groups.

All nine produced early births after pairing, averaging 48.1 versus 15.8 unchanged. Eight still died. For example, origin 24 had just two individuals at intervention. Pairing them produced nine births in the first 128 ticks, yet the population died 591 ticks into the continuation.

Restoring initial site fields saved five of the nine. These were the only five recovered by any intervention. Four died in every branch. Clearing damage alone saved one. A full site reset changes the amount and location of food as well as site history. Across all starts it reduced mean total food from 70,293 to 52,783 while increasing food on occupied sites from 11,197 to 13,669. The survival advantage over clearing alone remains uncertain. One placement key per origin also leaves layout-specific variability unresolved.

The next useful test would vary the spatial distribution of food while preserving total stock and existing individuals. It should include continuing mutation, several placement draws per origin and genuinely fresh origins. Count those placement draws as repeats within origins.

## Verification

The [reproduction commands](REPRODUCE.md) use revision `299c713`. All 672 historical source and host rows matched. All 96 unchanged branches matched the earlier mutation pause on 13 counters. An independent check compared all 960 records against the raw outputs and earlier 1,800-tick census, then recovered all 20 contrasts and interval limits from resampling multiplicities. Re-reading the numbered records regenerated all three tables byte for byte.

| Output | SHA-256 |
| --- | --- |
| `panel.csv` | `b8341f36b7c36e12212ef4f3a06bdcbe683dc110248d191054470fc08363b469` |
| `summary.csv` | `830cf8f2c2d8460d84ac4c2b5f364def985a1280228acf883e36bd1fb227c4f3` |
| `effects.csv` | `d29c514a0fce0a2024e9c950ceca7dcdeabc3f22cb1e1868c62e6e2acc354b10` |
