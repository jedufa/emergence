# Which populations used the extra capacity?

We ran the [locked design](PLAN.md) at 79735ed on 64 origins shared across
all tasks and arms. That yielded 576 founder trajectories and 18,432
measurement windows including challenge copies. All counts below use
64 origins per condition. A copy of the same population is a paired test.
Every founder already had a basic energy-dependent foraging policy. The
additional chromosome started with **one blank unit per copy**. For a test
of birth from no additional genes see [empty](../empty/RESULTS.md).

## Survival

| Environment | Living sources, grow / cap / recent | Intact | Cap | Recent | Late cut | Target | Older |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary energy | 62 / 64 / 63 | 37 | 0 | 0 | 0 | 19 | 34 |
| Alternating energy | 64 / 64 / 64 | 40 | 0 | 0 | 0 | 0 | 39 |
| Four-tick cue | 64 / 64 / 64 | 60 | 0 | 0 | 1 | 1 | 59 |

Cap limits chromosome length from founding. Recent allows physical growth
but restricts history from founding. Late cut applies that same restriction
only at the shock. In the first two tasks the added circuit receives
only the agent's ending balance. The final row is a designed forecasting
control. All challenge paths continue mutating. The experiment measures
the value of access during evolution, without freezing the controller at
57,600. Native body, clock and environmental traces persist in every arm.

All three tasks met the five-part useful-history criterion in the
[planned 36-contrast bootstrap](contrasts.csv). The strongest energy
result is the alternating task. Its intact survival advantage over each
of the four relevant controls was 62.5 percentage points with adjusted
bounds of 42.2 to 81.2. The selective timing criterion passed for
alternating energy and the cue. Only the cue established survival above
one half after adjustment. This is separate from beating a control.

**Sensitivity check after seeing the results.** Ordinary energy barely
passed the bootstrap comparison with target. It won 26 origins and
lost eight, with an adjusted lower bound of 1/64. A two-sided exact test
on those discordances adjusted by 36 gives p = 0.106. Call that specific
effect method-sensitive. The direct cut to one reading was stronger,
37 wins and no losses. Older beat target 26 to 11 and did not pass the
planned adjustment. This leaves ambiguity about which balances mattered.

## Physical width and functional use

Means below weight every origin equally and set missing ratios to zero,
including the two lost ordinary grow sources. K is the target reading age.
The last two columns give structural upper bounds on the fractions of
agents that could respond to the target or older intervention.

| Task | Width | Silent | Recent | At six | Depth ≥ K | Depth ≥ K+1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 4.069 | 3.521 | 3.161 | 25.2% | 77.3% | 54.7% |
| Alternating | 4.465 | 3.664 | 4.128 | 30.6% | 70.6% | 39.1% |
| Cue | 5.199 | 3.730 | 4.106 | 54.8% | 80.6% | 43.7% |

Ordinary and cue passed both tests for excess width. Alternating exceeded
its silent controls by 0.801 units, adjusted range 0.382 to 1.182. Relative
to recent the difference was 0.338, adjusted range −0.091 to 0.790.
This task supplied strong evidence for useful history, with **unresolved
excess width** under the two-control rule. Its depth advantage over recent
also missed by a small margin. All tasks passed the depth majority and
hard-minus-target breeder comparisons. See the [complete effect table](contrasts.csv)
for unrounded estimates, pointwise and adjusted bounds, wins and losses.

Equal growth and shrinkage rates push a population away from its starting
floor even without selection. The longer of two copies sets expressed
width. Silent lengths follow parental choices and can hitchhike. They are
two extra streams per selected family. Recent is a separate evolving
control with different opportunities for survival. More units also buy
more mutation draws. The data do not isolate a universal benefit per unit.

## Matched decisions

The signed response is the mean within-origin fraction gathering only
after the favorable input minus the fraction gathering only after its
opposite, over the final three mild windows. Eligible counts and checks
are pooled separately below. A decision change includes nongather actions.

| Task | Origins with probes | Eligible / checked | Changed choices | Signed response | Adjusted range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 62 | 2,059,027 / 12,030,857 | 862,072 | +0.332 | +0.188 to +0.473 |
| Alternating | 64 | 2,198,821 / 12,417,883 | 829,465 | +0.339 | +0.226 to +0.457 |
| Cue | 64 | 12,133,451 / 12,419,032 | 2,288,060 | +0.173 | +0.135 to +0.206 |

The [alternating example](../lineage/README.md) shows a change in the
winning action with the two latest balances held constant. The cue probes
include movers, so sensitivity cannot be read as forecast accuracy.

Across challenge decisions the proportions with a changed **score vector**
on late cut, target and older paths were 19.30%, 13.49%, 5.29% for ordinary,
12.51%, 10.59%, 4.41% for alternating and 35.99%, 29.03%, 12.99% for cue.
The paths diverge and have different durations. Older cannot act on a
width-K controller, and even a single substituted balance can distort
multiple differences. Unequal reach precludes interpreting these as
isolated information values of particular lags.

## Development and parity

The development grid used 176 settings. Each challenge here lasted just
3,600 ticks. At the final training boundary the following counts survived
intact. Every corresponding pilot cut failed. The pilot cut started
reconstruction at zero, before we standardized the main comparison on
repeating the oldest accessible input.

| Pilot | Training | End-of-training challenges surviving |
| --- | ---: | --- |
| energy | 28,800 | 6/32 ordinary, 6/32 alternating |
| signal | 28,800 | 16/16 at delay two, 5/16 at three, 5/16 at four |
| long | 57,600 | 14/16 ordinary, 14/16 alternating, 15/16 cue four, 7/16 cue five |

The development settings share seeds. We selected a common favorable
configuration and a four-tick cue. The longer cue failures remain in the
development evidence. Recreate these trials from this directory.

```bash
g++ -std=c++20 -O3 -fno-strict-aliasing -DDUET_UNITS=2 pilot.cpp -o /tmp/growth-pilot
for task in energy signal long
do
  python3 pilot.py /tmp/growth-pilot "$task.csv" "$task" 2
done
```

[Bridge](bridge.cpp) checks the fixed-two ranked specialization against
the earlier implementation. An initial comparison diverged because the
old challenge observer only starts collecting balances at the switch and
cannot change the first two decisions. The new observer has pre-shock
history. We aligned that boundary **only for the parity test**. The two
experiments retain their specified policies. Native row bytes, active
alleles, working state and activity counts then matched at every tested
boundary. Seed 1855422096 died at 58,720 intact and 58,259 restricted.
Seed 1050000013 reached 72,000 intact and died at 58,306 restricted.

```bash
g++ -std=c++20 -O3 -fno-strict-aliasing -DDUET_UNITS=2 bridge.cpp -o /tmp/growth-bridge
printf '1855422096 28 1\n1855422096 28 0\n1050000013 28 1\n1050000013 28 0\n' |
while read -r seed count cut
do
  echo "$seed $count $cut" | /tmp/growth-bridge
done
```
