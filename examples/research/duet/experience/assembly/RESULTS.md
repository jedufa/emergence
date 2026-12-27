# Ordinary mating can be established from the original policy variation

In 256 new matched starts, **37 populations survived to step 4,800 with
all mutations disabled** when parents could transmit different parts of
their two homologs. Only three survived when each parent transmitted
one whole homolog. All 37 had descendants reproducing under the ordinary
rest-only rule. In a separate treatment that could transmit only unchanged
founder policies, 12 survived.

The starting matrices were random, one independent draw per founder,
with no prescribed way to gather and no added memory units. We allowed
a gathering parent to reproduce for 2,400 steps before requiring both
parents to rest again. These results concern establishment after that
opportunity. They leave open how often establishment occurs without
assistance, whether it lasts and whether a population can adapt to a
later food hazard.

## Which inheritance rule mattered?

[Plan](PLAN.md) at 1b613df. Each row represents the same 256 seeds. The
first birth occurred in 254 of them, with identical first opportunities
across arms. A founder lives at most 512 steps. A parent needs at least
60 energy and gives 15. Each child starts at 30. Rest breaks even before
extra charges. After closure successful reproduction requires both
parents to have obtained energy previously and to rest together now.

| Inheritance and edits | Rest/rest birth to two nonfounders by 2,400 | Alive at 2,400 | Any birth after closure | Birth to two parents born after closure | Alive at 4,800 |
| --- | ---: | ---: | ---: | ---: | ---: |
| founder · copy a single parent's intact policy | 87 | 60 | 51 | 42 | 12 |
| whole · whole homologs, no edits | 69 | 41 | 33 | 21 | 3 |
| mix · independent blocks, no edits | 82 | 63 | 59 | 56 | 37 |
| linked · whole homologs, both edits | 71 | 49 | 46 | 36 | 23 |
| native · edit native weights and traits only | 93 | 66 | 62 | 59 | 54 |
| memory · edit added strands only | 82 | 60 | 55 | 47 | 36 |
| early · edit both only through 2,400 | 93 | 64 | 61 | 54 | 51 |
| late · edit both only after 2,400 | 82 | 63 | 59 | 54 | 33 |
| full · edit both throughout | 93 | 64 | 61 | 54 | 49 |

Native, memory, early, late and full all use independent blocks. Every
arm preserves the two physical parents, mating and space requirements,
and sexual inheritance of traits. A whole-homolog child receives one
homolog from each parent. Its expressed coefficients are their integer
midpoints, so even this child can have a policy absent at founding.

Each cell below gives wins, losses and ties for the first arm, then the
adjusted two-sided p value. Both binary outcomes had to pass in the
predicted direction. There were 20 tests. A matched seed contributes
once per test.

| Predicted advantage | Birth to two post-closure parents | Survival to 4,800 |
| --- | ---: | ---: |
| whole over founder | 12/33/211 · 0.0492 | 3/12/241 · 0.703 |
| mix over whole | 44/9/203 · 0.0000244 | 35/1/220 · 0.0000000215 |
| full over linked | 36/18/202 · 0.397 | 38/12/206 · 0.00612 |
| full over mix | 32/34/190 · 1 | 32/20/204 · 1 |
| native over mix | 39/36/181 · 1 | 38/21/197 · 0.727 |
| memory over mix | 2/11/243 · 0.449 | 5/6/245 · 1 |
| full over native | 6/11/239 · 1 | 7/12/237 · 1 |
| full over memory | 34/27/195 · 1 | 33/20/203 · 1 |
| full over late | 31/31/194 · 1 | 33/17/206 · 0.657 |
| full over early | 1/1/254 · 1 | 0/2/254 · 1 |

**Only mix over whole passed both tests.** The first result for whole
over founder went against the prediction. Under ongoing edits the survival
advantage of independent blocks passed, while its ordinary-birth comparison
missed. Full versus mix leaves uncertainty about the effect of mutation
on establishment. Observed success without edits answers the narrower
question of necessity in these conditions. It cannot establish that
mutation has zero effect. These data have no test of memory’s value
in a later, more challenging environment.

## What was already in the founders?

In mix, 674,668 transmitted policy strands combined alleles in a way that
differed from **both** intact strands of their transmitting parent.
The 472,733 newborns included 472,730 with expressed native coefficients
absent from their own start. These counts include ordinary midpoint
averaging. Among all 210,998 births after closure at least one parent
of each had a non-founder matrix. This number alone tells us nothing
about whether the new coefficients changed an action. The independent
[linkage test](LINKAGE.md) inspects decisions directly.

Founder disables new policy combinations altogether. In its first
surviving example by seed, 4180573437, two gathering parents had the
first child at step 30. The first pair of resting nonfounders reproduced
at 340. At closure 360 agents were alive. Over 2,400 further steps there
were 6,664 ordinary births, 3,379 of those children became parents,
and 355 agents remained. Every inherited action matrix matched a founder.
Trait combinations, spatial context and which policies were common could
still change. An observed path alone cannot separate selection from drift.

Across the nine treatments, all 298 surviving histories had at least
one rest/rest birth to two nonfounders during the opening. They came
from only 94 different seeds. In full the split was 49/93 with that
earlier event versus 0/163 without. But 63 of the 64 worlds still alive
at closure already showed it. Within this group survival was 49/63
versus 0/1. This gives little information about forecasting the fate of
a still-living population. We never used the retrospective marker to
continue or discard a world.

## Do point edits in one class explain the difference?

[Supplement](COMPONENTS.md) at aa93b24. These are matched continuations
of the design on the same starts. All four settings use independent
blocks and keep extra strands empty.

| Editable loci | Policy hits | Trait hits | Birth to two post-closure parents | Alive at 4,800 |
| --- | ---: | ---: | ---: | ---: |
| None | 0 | 0 | 56 | 37 |
| Policy only | 4,204,161 | 0 | 57 | 53 |
| Traits only | 0 | 517,306 | 56 | 43 |
| Both | 4,176,519 | 596,730 | 59 | 54 |

No test in the separate family of eight passed. The largest apparent
survival gain from adding policy edits to mix had 33 positive, 17
negative and 206 tied seeds, adjusted p = 0.263. The ordinary-birth
comparison was 30/29/197. Adding trait edits to mix gave 14/8/234 for
survival. Adding trait edits when policy edits were already allowed
gave 21/20/215. Adding policy edits when trait edits were allowed gave
36/25/195. The seven other adjusted p values were 1. The raw hit counts
reflect unequal locus counts and changing numbers of births.

We also inverted the fair bit choosing which parent's intact founder
policy was copied. The mirrored runs had 16 survivors, the originals 12.
Only four origins survived both ways. Eight survived only on the first
path and 12 only on its mirror. The 24 origins surviving on either path
illustrate that the choice can matter. Counting them as 24 successes
under a single transmission rule would mix two opportunities per seed.

All 410 survivors across the 12 treatments had the earlier resting
birth to two nonfounders. They represent 108 distinct seeds. See the
independent [follow-up design](LINKAGE.md) separating policy and
trait assortment.

## Scope of the evidence

| New simulation work | Histories | Steps until death or horizon | Decisions | Births |
| --- | ---: | ---: | ---: | ---: |
| Primary | 2,304 | 3,463,498 | 590,623,058 | 3,880,679 |
| Supplement | 768 | 1,152,110 | 206,740,630 | 1,350,549 |
| Total on 256 starts | 3,072 | 4,615,608 | 797,363,688 | 5,231,228 |

The total excludes all replays. The original 16 controls reproduced the
32 opening-screen records and the state and event digests through step
512 or death. The 96 alternate histories reproduced both rows for every
arm at the eight specified indices. All six regenerated tables matched. The main panel was generated with the runner at 0addea0. Later
extensions split native point edits and added a build for the independent
assortment study. [Instructions and column definitions](README.md) cover
the separate data files, summary tables and evidence checks.
