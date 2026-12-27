# Why change the family budget?

The [first feedback study](RESULTS.md) cleared one extra unit of waste per site and tick. In a new set of 96 origins we removed that extra sink. Conservative exchange was enough for some populations to acquire and transfer the response. The original waste dynamics alone eliminated every source before the second risk stage. This is a result for the specified founders and environment.

## Separate acquisition from transfer

We crossed three training environments with the same three recipient environments. Entries count surviving populations at 7,200 test ticks. The denominator is 96 each time. The final source count is after 14,400 ticks. Empty sources give blank host populations. All such hosts died.

| Training environment | Sources alive | Ordinary host | Extra removal | Local exchange |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | 0 | 0 | 0 | 0 |
| Extra removal | 95 | 0 | 95 | 93 |
| Local exchange | 48 | 0 | 47 | 46 |

The 93 transfers from extra removal to exchange show that living under exchange was easier than acquiring the trait there. Exchange moves existing waste across neighboring sites with divisor four. It conserves total waste during the move, while spreading the waste can increase subsequent ordinary clearance.

Of the 96 starts with local exchange throughout, 46 survived intact, 45 with recurrence cut and 38 with continuing native and circuit mutation. With feedback zeroed, inverted or randomized, none survived. Raising mating eligibility only after transfer from 30 to 31 left 43 survivors. Raising it to 61 or 100 left none. At 61, offspring with 60 units of initial endowment needed additional energy before mating. There were still early births, but no late breeders under either real or zeroed feedback.

## Planned differences

The [protocol](TRANSPORT_PLAN.md) uses 20,000 common origin resamples with Bonferroni percentile limits over nine tests. Positive differences favor intact local exchange. Breeding counts include only individuals both born and becoming parents in the final 5,400 ticks.

| Measure | Mean | Family interval |
| --- | ---: | ---: |
| Survival above 50% | −2.1 pp | −15.6 to 11.5 |
| Survival over ordinary throughout | 47.9 pp | 34.4 to 61.5 |
| Advantage from training with exchange | 47.9 pp | 34.4 to 61.5 |
| Advantage from testing with exchange | 47.9 pp | 34.4 to 61.5 |
| Breeders over best scrambled or absent signal | 14,355 | 10,070 to 18,664 |
| Breeders over last sign alone | 772 | −1,104 to 2,645 |
| Continuing mutation, survival above 50% | −10.4 pp | −24.0 to 3.1 |
| Continuing mutation, breeders over zero input | 11,952 | 7,968 to 15,893 |
| Eligibility 61, breeders over zero input | 0 | 0 to 0 |

All three planned comparisons of exchange with ordinary dynamics were positive. Each includes the effect of collapse in the ordinary environment. Neither majority criterion passed. The interval with zero variation records identical observed failures. It does not imply a known population effect of exactly zero.

## Search after the failure

The [eligibility screen](eligibility.py) reused just four earlier development origins. It tested 84 cases under different founder cutoffs, minimum energies and clearance settings. Even raising the starting forager cutoff to 64, 72 or 96 failed to rescue the 61 threshold with the original jungle law. Changing the child's energy alone can remove energy from the family, so we kept the 144 expense cases separate from the 104 cases with exactly balanced payments.

The balanced screen varied parental payments of 15, 19, 23, 27 and 30, eligibility one above twice that payment, and two initial forager cutoffs. Selected comparisons also restored the original asymmetric jungle law. With the standard cutoff of 32, exchange and symmetric jungle, all four 15-unit starts survived with the energy-change sign, including ongoing mutation, and none survived with zero input. These exploratory choices led to a [prospective balanced experiment](EARNED_PLAN.md) on new starts. See [the results](EARNED.md) for what survived replication.
