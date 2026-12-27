# What accounted for the extra births?

Keeping gatherers eligible yielded **639,529 more births** across the
matched worlds after step 2,400 and before high risk. Of that difference,
**636,297 (99.5%) came from four origins where closing eligibility
led to extinction**. Among 21 origins living under both rules at 57,600,
there were only 3,232 additional births and 3,231 additional deaths
with continued eligibility. In this experiment a large aggregate
difference mainly reflected how long populations stayed alive.

This [exploratory comparison](CLOSURE_PLAN.md) was fixed at 4ad83d0
after partial observation of [the local panel](LOCAL_RESULTS.md).
It reuses the 96 origins from K=4. Each started with independent
random policy matrices, energy 30, empty added loci and personal
fees throughout. K=4 always allowed gathering or resting parents.
The additional histories differed only in requiring both parents
to rest starting at step 2,401. All 96 pairs agreed on their exact
512-step prefix and all common measurements and founder masks at
2,400. The 71 already extinct were retained with zeros, and their
records continued to agree.

## Matched outcomes

All 25 entrants in each arm produced a rest/rest birth after the
switch. Activity below counts only steps 2,401–57,600, from the same
10,642 living agents in each arm. The two means weight each of the
25 entrants equally, including those subsequently lost.

| Measurement | Keep eligible | Close eligibility |
| --- | ---: | ---: |
| Active worlds at 4,800 | 25 | 22 |
| Active worlds at 57,600 | 25 | 21 |
| Living agents at 57,600 | 12,800 | 10,751 |
| Mean population per elapsed step | 507.92 | 436.51 |
| Elapsed steps | 1,380,000 | 1,167,281 |
| Decisions | 700,935,373 | 589,389,187 |
| Births | 4,039,179 | 3,399,650 |
| Deaths | 4,037,021 | 3,399,541 |
| Mean births per 1,000 decisions | 5.763 | 5.112 |
| Worlds with a living deep path at 57,600 | 5 | 5 |

Pooling decisions instead gives 5.763 and 5.768 births per 1,000.
This weights a world by its actual decision count. Briefly surviving
populations exert little influence on this second comparison. The
tests use one outcome per matched origin. None passed the planned
two-sided exact sign tests after multiplying p by five.

| Direction | Endpoint | Wins | Losses | Ties | Adjusted p |
| --- | --- | ---: | ---: | ---: | ---: |
| Keep over close | Total births | 17 | 8 | 71 | 0.539 |
| Keep over close | Births per decision | 15 | 10 | 71 | 1 |
| Close over keep | Alive at 57,600 | 0 | 4 | 92 | 0.625 |
| Close over keep | Alive at 72,000 | 0 | 0 | 96 | 1 |
| Close over keep | Living deep path at 57,600 | 5 | 5 | 86 | 1 |

The five worlds with a structural path spanning three or more readings
under each rule were disjoint. No intact or restricted history survived
to 72,000. Median elapsed time after risk increased among those entering
the challenge was 1,031 steps with continued eligibility and 894 after
closure. There is no evidence here of a challenge survival advantage.

## Decomposing the difference

The following split is descriptive and was chosen after observing
outcomes. We group by survival at 57,600. Conditioning on an outcome
can change which histories are being compared.

| Origins | Births, keep | Births, close | Difference | Difference in deaths |
| --- | ---: | ---: | ---: | ---: |
| Living in both arms (21) | 3,400,826 | 3,397,594 | +3,232 | +3,231 |
| Living only with continued eligibility (4) | 638,353 | 2,056 | +636,297 | +634,249 |
| Extinct before the switch (71) | 0 | 0 | 0 | 0 |

In the first row, 2,198,930 births involved a gathering parent under
continued eligibility. The rest/rest count was 1,201,896 versus
3,397,594 after closure, a difference of −2,195,698. The resulting
total birth difference was 0.095% of the closure count. This is
arithmetic across histories. We cannot identify a particular
rest/rest child displaced by a particular gathering couple.

In the second row, seeds 4190452152, 4190704464, 4190736003 and
4190788568 lasted 6,080, 819, 453 and 729 further steps after closure
respectively. These four account for the entire 212,719-step difference
in exposure. The comparison does not imply a strong general effect of
keeping eligibility open. It demonstrates why aggregate births alone
can mislead.

## Audit

[Reproduce and verify](README.md) with the standard library for
verification and C++20 g++ on little-endian Linux to rerun. The
additional 96 intact paths, including their common beginnings and
the challenge, covered 1,297,752 steps, 607,657,648 decisions and
3,527,987 births. The K=4 records already belong to the local study.
The new tables in `closure/res` count post-switch activity separately
from challenge activity and use no observations from private copies
in the intact totals.
