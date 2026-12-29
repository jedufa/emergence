# The faster clock showed a smaller benefit and missed the replication rule

[Plan](../../held_loop.md) · [Map outcomes](populations.csv) · [Totals and phases](summary.json) · [Omission checks](sensitivity.json) · [Checksums](receipt.json)

The [first isolation](../isolated_loop/README.md) suggested that replacing
one old energy reading impaired survival when food quality advanced every
four ticks. We repeated the comparison with eight different donors from
the same selected population, six new starting sites, 12 new address
permutations, shifted phases and rotating slot assignments. Each condition
has 576 matched trials at each clock. Living energy sums end balances at
tick 192, counting deaths as zero.

**The replication missed one of four planned checks.** All four pooled
contrasts were positive. Each also needed a strict win on at least eight
of 12 maps. The survival advantage was larger at four ticks than at 32
on seven maps, with four losses and one tie.

| Intact minus flattened | Survival | Maps + / tie / − | Living energy | Maps + / tie / − |
| --- | ---: | ---: | ---: | ---: |
| 4 ticks | +21 | 8 / 0 / 4 | +1,798 | 8 / 0 / 4 |
| 32 ticks | +7 | 5 / 3 / 4 | −442 | 6 / 0 / 6 |
| Difference, 4 minus 32 | +14 | 7 / 1 / 4 | +2,240 | 8 / 0 / 4 |

At four ticks, intact alone survived in 54 pairs and flattened alone in
33. Intact won 100 pairs on living energy and lost 90. At 32 ticks these
counts were 19 and 12 for survival, 35 and 61 for energy. The survival
advantage at four ticks was 3.6 percentage points, down from 34.9 in the
first assay. The donor, site, slot and phase changes prevent attributing
that reduction to a single cause.

## Alternative explanations

| Private input at scoring | Alive at 4 | Living energy at 4 | Alive at 32 | Living energy at 32 |
| --- | ---: | ---: | ---: | ---: |
| Intact | 412 | 46,439 | 431 | 66,244 |
| Flatten seventh reading to sixth | 391 | 44,641 | 424 | 66,686 |
| Reflect in the opposite direction | 407 | 46,590 | 437 | 67,066 |
| Last two readings | 261 | 52,188 | 355 | 90,675 |
| Last three | 439 | 42,179 | 421 | 63,549 |
| Last four | 307 | 61,720 | 399 | 101,509 |
| Last six | 150 | 24,846 | 343 | 81,281 |
| Zero private output | 342 | 43,250 | 257 | 50,234 |
| Age parity only | 413 | 38,646 | 275 | 42,292 |

At four ticks, three readings and age parity both exceeded
intact survival, while four readings retained the most energy. Reflection
retained slightly more energy at four ticks and improved both outcomes
at 32. The original seventh reading did not consistently outperform other
score inputs.

We also changed the input at the identical decision state without advancing
that branch. On intact paths at four ticks, flattening changed 549 of 81,409
eligible actions and reflection changed 518. At 32 ticks the counts were
241 and 143 of 84,078. These changes could include a switch into or out of
gathering. Reflection clips synthetic balances below one. This occurred
61 and 49 times respectively in the probes and 63 and 48 times on the
physical reflection branches. Each full intervention acted at every
eligible decision, with real costs and subsequent opportunities determined
by that branch. At four ticks the flattened branch diverged at least once
in 234 trials, compared with 124 at 32.

## Dependence and checks

Removing any one site, slot or donor left both pooled advantages at four
ticks positive. Removing one site reduced the between-clock survival
contrast to zero. At four ticks the pooled survival advantages by starting
quarter were +8, +5, +8 and 0. The [omission file](sensitivity.json) uses
`start` for starting site and `fixture` for native slot. Signs vary within
both groups. The maps share the quality ring, one founder, controller ancestry
and fee schedules. Neither repeated decisions nor matched copies add
independent evolutionary origins. A scoring perturbation can disturb an
alternating response without demonstrating a forecast or learning.

Two serial CPU builds produced identical private traces for 10,368 trials
and 1,379,683 decisions each. Python checked hazards, fees, movement, signed
harvest, survival and the alternating recurrence. It reconstructed winners
from recorded native base scores and inherited private weights and matched
the first divergences to the probes. A separate recount of terminal
balances, survival, ticks and probe actions matched all 216 aggregate rows.
Only aggregate results and checksums are public.
