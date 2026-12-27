# How W32 foragers evolved a response to their own experience

A population of ordinary foragers began with zero weights in an additional three-unit circuit. Selection repeatedly produced units that subtract two personal energy readings. In an independent test, **95 of 96 populations survived transfer into a harder world**. None survived with the final level duplicated. When offspring had to earn their entire starting energy again before reproducing, **76 of 96 survived**. Suppressing access to the earlier reading only at units with exactly opposing weights left **zero** survivors under that stricter rule.

Read the [independent replication](experience/MODERATE.md), [mechanism and live action test](experience/PAIR.md), [work log and next experiments](WORKLOG.md) and [reproduction guide](REPRODUCE.md). These are CPU experiments using the serial W32 kernel. They do not change the default engine, reinterpret archived results as new evidence or use results from the [GPU week](../week/README.md).

## What the simulator supplied

We specified a native energy-sensitive forager, an architecture, two observations per completed tick, sexual transmission and a world where a previous gain can matter. Food can cost energy at a site for an unannounced eight-tick block. A gain at a site is useful information for the next action. No desired response, target difference, memory veto or fitness score for classification is supplied.

A unit with opposite weights on the two readings computes a scaled energy difference before adding its recurrent state. Across 73 successful donors in the mechanistic experiment, every donor supplied a majority of founders with at least one such unit. The [coefficient census](experience/opposed/README.md) includes actual inherited chromosomes before any host selection. Removing the earlier reading only from those units left six surviving populations. Retaining it only there left all 73. The useful computation arose under selection. We supplied the one-step history and have yet to demonstrate its origin in this ecology.

## Which combination worked?

- Keep food risk at 224 per 1,024 during 14,400 ticks of evolution. Use 384 per 1,024 in a fresh host for 7,200 ticks. Use a separate phase at each site.
- Move waste locally with divisor four, retain ordinary decay and turn on symmetric jungle dynamics. The study adds no waste sink.
- Charge each parent 15, give a child 30 and require 31 to breed during evolution. In the stronger transfer require 60. The [first-payment ledger](experience/parity/PAYMENTS.md) shows why even the smaller threshold matters.
- Feed energy before and after the tick, both centered at 32, to three ternary units. Start both copies of all 36 coefficients at zero. Let every unit influence all seven action scores. No weights are fitted during an individual's life.
- Measure survival, intake, transfer into fresh hosts and reproduction by children born in the late window. Check what happens when the information is removed selectively.

The [schedule comparison](experience/STATIONARY.md) found 94 surviving transfers after constant moderate risk, 74 after a rising schedule, one after constant risk near its average and none after full risk from the outset. The follow-up with 95 successes independently repeated the moderate condition. The settings are a demonstrated working combination. The search did not establish an optimum.

## Why birth counts obscured the behavior

In [1,280 rest-only worlds](ledger/README.md) food intake was zero, yet 208,196 children became parents before all populations collapsed. In a separate [rare-variant experiment](../delay/invasion/RESULTS.md), an introduced delayed controller became a majority in every one of 80 worlds while the total number of newly breeding individuals fell in every comparison. The [feedback timing competition](experience/invasion/README.md) found the opposite error too. A slower response produced more breeding offspring and more deaths in isolation, then lost ground in direct competition. Population turnover and the spread of a heritable behavior answer different questions.

## What remains fragile?

With both mutation sources active during the stricter replication, 57 of 96 populations survived. The adjusted interval did not establish majority survival. In the separate [36,000-tick extension](experience/PAYMENT.md) with ramp-trained donors, 53 of 96 survived the strict condition. A [current-level-only circuit](experience/level/RESULTS.md) depended on recurrence in a more permissive ecology, yet it could often tolerate replacement of one earlier reading. [Combining those constraints](experience/level/STRICT.md) failed in development. There is no evidence here of open-ended complexity, cooperation or acquisition of an arbitrary new sensor.

## Other results in this investigation

- [Two forecasts](RESULTS.md) and [individual live actions](LIVE.md) show how predictions with different delays can be combined. [Retention](RETENTION.md) tracks erosion when only one forecast matters.
- [Longer delays](DEPTH.md), [exact reachable states](reachable/README.md) and [sign agreement](AGREEMENT.md) test more demanding decision rules.
- [Ecological recovery](RECOVERY.md), [a timing exception](anomaly/README.md) and [different acquisition schedules](ramp/RESULTS.md) account for successes and failures that disappeared in averages.
- [Personal feedback](experience/RESULTS.md), [local waste exchange](experience/TRANSPORT.md) and [earned reproduction](experience/EARNED.md) trace the steps from supplied predictions to the two energy levels.
