# Two changes of preference in one continuous population

The [plan](PLAN.md) at d2f93ee used 24 new seeds in both orders of the
two irregular food schedules. All 48 populations survived the three
mild periods and had eligible observations. The same families, sites
and mutations continued through both switches. No risk challenge, no
storage fee and no direct tick parity input. The prepared forager starts
with two empty strands of memory genes.

A negative score favors a recent gain. A positive score favors an earlier
gain. Each comparison puts the same two outcomes in opposite orders.
The live test uses the population's circumstances. The second test
gives every inherited policy the same cases and resets its working
state. It is still sensitive to which policies the population contains.

| Order and measurement | 57,600 | 115,200 | 172,800 | Paths with all three margins above 0.10 in the predicted direction |
| --- | ---: | ---: | ---: | ---: |
| 121, live | −0.297 | +0.135 | −0.202 | 5/24 |
| 212, live | +0.185 | −0.127 | +0.203 | 1/24 |
| 121, standardized | −0.207 | +0.033 | −0.147 | 1/24 |
| 212, standardized | +0.119 | −0.031 | +0.103 | 0/24 |

With the fixed reference policy the descriptive counts were 4/24 and
1/24. These are averages over origins, never pooled agent counts.

## The full population claim failed on both measures

The paired differences in changes were reliable. The differences between
orders at each later endpoint were too uncertain. Each entry gives wins,
losses, ties and adjusted p (exact, two-sided, factor ten).

| Contrast | Live | Standardized |
| --- | --- | --- |
| First endpoint | 22/2/0, 0.000359 | 19/2/3, 0.00221 |
| Second endpoint | 18/6/0, 0.227 | 17/7/0, 0.639 |
| Last endpoint | 19/5/0, 0.0661 | 17/6/1, 0.347 |
| Change across first switch | 23/1/0, 0.0000298 | 21/3/0, 0.00277 |
| Change across second switch | 21/3/0, 0.00277 | 20/4/0, 0.0154 |

The opposite histories share seeds. The five tests within each column
also use overlapping data. Three passes out of five cannot substitute
for the planned five.

## The sole path passing both strict tests

Seed 3850093767, order 121, index 16. In its own world the scores were
−0.4913, +0.7571, −0.7718. In the common test they were −0.4015, +0.5995,
−0.4806. The middle preference reflected both a positive earlier effect
(+0.3155) and a negative recent effect (−0.2841). Preference alone does
not measure how strongly a controller uses the earlier reading.

Running [replay.py](replay.py) by itself matched every byte of the
72 windows and the six standardized measurements. This is a trajectory
selected by the visible result under a fixed rule. It shows what
successive generations can do under these conditions. It does not show
one individual learning or a typical rate of adaptation. See
cycles/res/periods.csv, paths.csv and effects.csv in the archive.
