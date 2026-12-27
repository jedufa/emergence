# Can random action schedules start a population?

## Freeze before the 48 new origins

Earlier development used 72 short [pilot](pilot.cpp) settings on old keys,
then keys 1050000013 + 2111 × i for i from 0 to 3 at policy gains 8 and
32. Random adjacent pairs at gain 8 sometimes persisted. One full branch
pilot at the first key suggested a benefit of a gradual risk increase.
These choices favor an opportunity for success. Development provides no
additional observations for this test.

Use 48 matched origin sets in order, seed 1951000017 + 42131 × i for
i = 0…47. All three arms per seed and every branch are fixed below.
Retain all failures, including worlds without a suitable founding pair.
A technical retry uses identical inputs. No extension, replacement, tuning
or stopping on partial results. The fixed single-world demonstrations are
index 0, near, both direct and gradual, regardless of outcome.

## What is supplied

Use the CPU [growth study](../growth/PLAN.md) energy condition, with
ordinary eight-tick hazard blocks. Use the original dense W32 placement
and traits, setting every founder's balance to 30. A mating requires two
eligible neighbors of opposite trait sign at 60 or more. Each pays 15,
the newborn starts at 30. Keep symmetric jungle, divisor-four conservative
waste transport, both mutation systems and the extra end-of-tick balance
input. Each founder has two blank one-unit chromosomes. Width cap 6,
point rate 8/1024, each resize direction 24/1024, blank extensions, ordered
links and motor gain 96 all match growth.

Replace every native policy locus on both copies. For each of 128 families
draw two actions independently and uniformly to 32-bit resolution from
all seven actions. If equal, bias that action by 8 on the bias feature.
Otherwise put −8 and +8 on the native tick parity feature to choose the
first action on even ticks and the second on odd ones. All other policy
weights start at zero. The choice of actions is random. The two-tick clock,
dense placement, opposite-sign neighbors and duplication are supplied. A
rest/gather schedule occurs with probability about 2/49 per draw pair.
No founder is assigned an energy-dependent foraging response. The clock
can already put a pair in position to harvest and mate. Descendants can
mutate away from it. This is a designed founder distribution.

* **Near** gives slots 2j and 2j+1 the same family j policy.
* **Far** gives slot 2j family j and 2j+1 family (j+64) modulo 128.
  This preserves the complete set of starting policy chromosomes within
  each mating type and the same occupied sites. Matching policies can
  still occur by chance. Founders share policies, not all traits. The
  recorded adjacent count covers only designated horizontal pairs with
  the same rest/gather order. W32 displaces slot 34.
* **Recent** repeats near but limits the extra circuit at action time to
  one recent balance for the whole run. Pad older readings with that value
  up to the available age and width. Actual state updates continue.

## Timing

All arms run 24 source windows of 2,400 ticks at risk 144/1024. Hard
tests use four windows of 3,600 ticks at 384/1024. Carry state, fields,
clock, ancestry and mutation through every boundary. Fork the complete
world on the same origin. The fork itself provides no new replicate.

| Path | Starts from | Treatment | Ends by tick |
| --- | --- | --- | ---: |
| hard, all arms | source 24 | direct hard with arm unchanged | 72,000 |
| short, near | source 24 | direct hard with one-balance limit | 72,000 |
| flat → later, near | source 24 | six more mild windows, then hard | 86,400 |
| rise → peak, near | source 24 | six rising windows, then hard | 86,400 |
| blind, near | rise 6 | hard with one-balance limit | 86,400 |

Flat and rise windows each last 2,400 ticks. Rise risks are 176, 208, 240,
272, 304 and 336 per 1024. Compare peak to later for equal elapsed time
and identical future hazard addresses. Comparing peak to direct alone
also changes age and calendar timing. A gain after rise can reflect
ecological carryover and selective mortality as well as policy evolution.

## Decision and scope

Count original seeds equally. A survivor has at least one active agent
at the end of the designated window. A descendant event is a birth with
at least one nonfounder parent. Breeders count distinct agents born within
the specified window that themselves became parents in that window. Count
births before extinction in that window and use zero for empty windows.
First-event clocks count completed ticks starting at one. Zero means absent.

For choice, use the [matched balance probe](../growth/field.hpp) at
absolute ticks congruent to 7 modulo 19. Hold the latest reading and native
inputs fixed and substitute the preceding balance for equal-magnitude gain
and loss. Include eligible same-site harvests with magnitude above 1
and both substitutes in range. Pool specified windows per seed and use
(favors − avoids) / probes, zero if no probes. This describes context-
and survival-weighted policy use. A probe alone cannot establish value
to the population. Compare intact and one-reading forks for that question.

Freeze one family of **16 signed means** in [study.py](study.py).

1. Near minus far in descendant presence by source 1, survival at
   source 24 and survival at hard 4. Also near survival at source 24 minus
   0.5. These four describe establishment and persistence.
2. Hard 4 survival near minus recent. For near, hard minus short, peak
   minus blind and peak minus later, each on final survival and final
   window breeders. These seven distinguish chronic restriction, immediate
   history dependence and the effect of replacing a flat wait by a rise.
3. Near choice in source 22–24, hard 4 and peak 4. Rise 4–6 minus flat
   4–6, and peak 4 minus later 4 on choice. Five means in all.

Use 20,000 common paired origin resamples with NumPy seed 19510717 and
the [shared percentile procedure](../../../delay/paired.py). Give nominal
95% intervals and Bonferroni bounds with tails 0.025/16. Require a strictly
positive lower family bound to support a tested advantage. Sparse,
constant or tied samples can have degenerate bounds. Keep descriptive
rates and comparisons separate. Evidence of history aiding persistence
requires the matching survival contrast, and a directionally interpretable
gain response requires the corresponding positive choice contrast.
