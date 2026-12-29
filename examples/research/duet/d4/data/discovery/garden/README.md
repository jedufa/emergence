# More successes at the same sites

**Exploratory common garden.** After moving hazards, more sampled
carriers survived all three test rules at the same starting location.
The number of locations where any one carrier did this barely changed.
A simple inherited response to favorable local conditions remains
plausible. In 82 of the 121 profitable seven-patch cases the organism
never moved during any of the three tests.

We copied natural inherited controllers and physiology from each of
26 established founders under each history. Eight unranked living carriers
per population were each tested in four clean starting positions. Each
case had 30 energy, 100 health, no previous observations and no peers.
Three separate copies faced static return, moving front and remapping.
The test lasted 192 ticks or until death. Two scoring conditions gave
14,976 trials in all. No copy or outcome returned to evolution.

| Upbringing | Survived all three / 832 | Gained on all three / 832 | Survived all three using latest only | Sites covered by one carrier / 104 | Sites covered allowing different carriers / 104 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 92 | 86 | 95 | 30 | 40 |
| One-patch steps | 105 | 100 | 107 | 29 | 36 |
| Seven-patch steps | 130 | 121 | 134 | 30 | 38 |

Each success in the first two columns requires the **same sampled
carrier at the same site** to pass every rule. A gain requires ending
alive above 30 energy on each test. Sites are founder-specific. Allowing
a different carrier for each challenge adds 10, seven and eight sites.
No carriers interact here, so mixed coverage cannot establish cooperation.
Only 20, 17 and 21 of 208 sampled carriers per history survived all tests
at multiple sites. Distinct carriers need not have distinct genotypes.

In a post hoc comparison, 66, 83 and 103 of those 208 carriers gained
energy on all three tests at one or more sites. Requiring gains at two
or more sites reduced these counts to **19, 17 and 18**. The apparent
advantage in profitable cases is concentrated at a single site per
carrier. Four sites are too few to rule out spatial generality.

Compared with fixed upbringing, 14 founders had more successful cases
after seven-patch steps, five had fewer and seven tied. The two-sided sign
test gives p = 0.0636 before multiple comparisons. One-patch steps gave
11, eight and seven. The [pilot](../../pilot/garden/founders.csv) had
23, 20 and 23 successes out of 160 per history. These are reused origins.
The 832 cases within a history are dependent. Treat this as a lead.

Removing all but the latest reading from private scoring did not erase
the pattern. It changed 269, 182 and 146 trial action histories. The
ordinary policy could still use current stock, energy and other features.
Differences could be inherited, compositional or conditional on which
population established. This short isolated test measures neither lifetime
learning nor reproduction under competition.

## Verification

The two builds reproduced all [individual outcomes](garden.csv) and
native tape hashes. The independent [Python check](../../../garden_verify.py)
recomputed processing charges across 1,282,622 discovery decisions,
recovering 18,724 charges. On the 651,799 decisions in trials without
movement it recovered 123,454 hazardous exposures. The check uses the
original field, phase, billing clock and fixture identity. It makes no
claim about reconstructing routes from aggregate counters.

[Protocol](../../../GARDEN.md) · [Founder summaries](founders.csv) ·
[Paired comparisons](../comparisons.json) · [Source and timing](receipt.json) ·
[Pilot outcomes](../../pilot/garden/garden.csv) · [Pilot build](../../pilot/garden/receipt.json)
