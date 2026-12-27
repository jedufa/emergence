# Did a gentler beginning prevent early losses?

The [schedule comparison](ESTABLISH_PLAN.md) at 9dd11e0 uses 96 fresh
pairs across three histories. The origin of the question was loss of
16 sources in [the duration study](DURATION.md). All source founders
receive native reserves, eligibility 31, the standard foraging policy
and an initially blank ordered circuit. During transfer eligibility
rises to 60 and risk to 384 per 1,024. Both mutations continue.
Every child starts with 30. This differs from requiring 60 and setting
every founder to 30 [from the first tick](../independent/RESULTS.md).

## Survival over time

| Training | Source 4,800 | 14,400 | 57,600 | Host 1,800 | 7,200 | Repeat 7,200 | Late breeders |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| constant | 85 | 75 | 75 | 71 | 71 | 0 | 5,459.8 |
| gentle | 96 | 75 | 75 | 72 | 72 | 0 | 5,523.2 |
| matched | 96 | 95 | 95 | 95 | 95 | 0 | 7,336.0 |

Constant means risk 224 throughout. Gentle starts at 128 for 4,800
ticks, then increases to 224. Matched stays at 216, the exact scheduled
mean of gentle. Counts include all failed donors. Breeders are children
born and themselves becoming parents in the last 5,400 host ticks,
averaged across all 96 intact arms. Repeat substitutes the latest
reading at scoring in an otherwise matched host.

Each schedule passed all three planned majority and timing tests. The
gentle start preserved 11 extra populations through tick 4,800 relative
to constant 224. That head start was entirely gone by 14,400. Against
the matched 216 schedule, the gentle schedule lost 23 transfers on net,
a deficit of 23.96 percentage points with a family interval of 11.46 to
37.50 points. The planned advantage of a gentler start failed.
Equal mean risk need not produce equal results. After observing the first
82 matched transfers, we planned a [replication](EDGE_PLAN.md) and a
direct early 216 versus 224 contrast on fresh origins. That contrast was
outside this panel's planned family.

## All 15 contrasts

Intervals use 20,000 common origin resamples. Survival is measured in
percentage points. Ties throughout a contrast can produce a degenerate
interval. The table describes this cohort and does not guarantee success.

| Paired effect | Mean | Family interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| constant survival over half | 23.96 pp | 10.42 to 36.46 | 71 / 0 / 25 |
| constant survival over duplicate | 73.96 pp | 60.42 to 86.46 | 71 / 25 / 0 |
| constant breeders over duplicate | 5,459.8 | 4,447.9 to 6,377.9 | 71 / 25 / 0 |
| gentle survival over half | 25.00 pp | 11.46 to 37.50 | 72 / 0 / 24 |
| gentle survival over duplicate | 75.00 pp | 61.46 to 87.50 | 72 / 24 / 0 |
| gentle breeders over duplicate | 5,523.2 | 4,551.7 to 6,418.7 | 72 / 24 / 0 |
| matched survival over half | 48.96 pp | 44.79 to 50.00 | 95 / 0 / 1 |
| matched survival over duplicate | 98.96 pp | 94.79 to 100.00 | 95 / 1 / 0 |
| matched breeders over duplicate | 7,336.0 | 7,030.0 to 7,484.7 | 95 / 1 / 0 |
| Gentle vs constant, 14,400 | 0.00 pp | −17.71 to 16.67 | 15 / 66 / 15 |
| Gentle vs constant, 57,600 | 0.00 pp | −17.71 to 16.67 | 15 / 66 / 15 |
| Gentle vs constant, host | 1.04 pp | −16.67 to 17.71 | 17 / 63 / 16 |
| Gentle vs matched, 14,400 | −20.83 pp | −34.38 to −8.33 | 1 / 74 / 21 |
| Gentle vs matched, 57,600 | −20.83 pp | −34.38 to −8.33 | 1 / 74 / 21 |
| Gentle vs matched, host | −23.96 pp | −37.50 to −11.46 | 1 / 71 / 24 |
