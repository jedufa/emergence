# Changing the representation changes the result

[Fixed plan](FLEXIBLE_PLAN.md) at d218fe6. All 96 new pairs saw every model.
The two units with all four possible links and signed weights worked more
often with energy centered at 32 than with raw energy. Ordinary transfer
improved by 23.96 percentage points. Allowing larger integer weights in
the centered model gave 96 surviving sources but only **5** successful
ordinary transfers. Source survival alone would have picked a poor design.

## Survival out of 96

Source counts follow 14,400 ticks. Each pair of columns shows intact and
duplicated input in a fresh host after a further 7,200 ticks. At 31 and
60 both mutation streams pause. In the last pair 60 applies and both
streams continue. The last two models receive the previous reading as well.

| Model | Source | 31 | Repeat | 60 | Repeat | 60 ongoing | Repeat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense | 94 | 63 | 13 | 47 | 0 | 46 | 0 |
| raw | 91 | 40 | 0 | 36 | 0 | 35 | 0 |
| integer | 96 | 5 | 1 | 4 | 0 | 3 | 0 |
| ordered | 96 | 60 | 5 | 49 | 0 | 50 | 0 |
| bias | 92 | 41 | 13 | 26 | 0 | 27 | 0 |
| ranked | 80 | 50 | 0 | 43 | 0 | 40 | 0 |
| pair2 | 95 | 91 | 0 | 85 | 0 | 81 | 0 |
| pair3 | 96 | 95 | 1 | 81 | 0 | 63 | 0 |

The ordinary timing and matched response criteria pass for dense, raw,
bias and ranked. None of the five formal majority tests at 31 passes.
Even with 63 successes the lower limit for dense touches zero relative to
half. The two stronger paired references have a supplied history and
different arithmetic. Their advantage does not isolate a single change.
The ordered, raw-level design replicated at 50 successes after 52 in
[the original study](ACQUIRED.md). Its advantage over unrestricted raw at
this duration remains uncertain.

## What the centered dense circuit used

At 31 only 4 survived severing all links. Dropping timing only on the
classified comparison channels left 10 successes, while retaining it
only there left 63. Removing it after nonempty gathers left 12, versus 59
after other actions. The intervention frequencies can differ. The action
itself and future events can diverge after the first altered choice.

Reconstructing from just the last two readings left **80** successes.
Its breeder advantage over intact is inconclusive after correction.
There is no positive evidence here that longer state history is required.
See [the channel census](ANATOMY.md) for a separate, same-origin
investigation of the exact computations and clipping.

## All planned contrasts

Survival differences and matched direction are in percentage points.
Direction is the average within-origin excess of preference over avoidance,
counted as zero without a probe. Breeders are children born and themselves
becoming parents within the last 5,400 ticks. Intervals use the paired
20,000-resample family of 30. Wins and losses for a majority comparison
are surviving and extinct origins.

| Paired effect | Mean | Family interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| dense survival over half | 15.62 pp | 0.00 to 30.21 | 63 / 0 / 33 |
| dense breeders over duplicate | 4,551.1 | 2,880.6 to 6,169.9 | 62 / 18 / 16 |
| dense matched direction | 53.81 pp | 40.13 to 66.89 | 66 / 25 / 5 |
| raw survival over half | −8.33 pp | −22.92 to 8.33 | 40 / 0 / 56 |
| raw breeders over duplicate | 3,375.9 | 2,150.1 to 4,701.9 | 40 / 56 / 0 |
| raw matched direction | 36.99 pp | 23.47 to 51.35 | 40 / 56 / 0 |
| integer survival over half | −44.79 pp | −50.00 to −36.46 | 5 / 0 / 91 |
| integer breeders over duplicate | 351.2 | −5.9 to 927.6 | 9 / 83 / 4 |
| integer matched direction | 3.60 pp | −0.39 to 10.65 | 5 / 89 / 2 |
| bias survival over half | −7.29 pp | −22.92 to 9.38 | 41 / 0 / 55 |
| bias breeders over duplicate | 2,507.0 | 994.9 to 4,006.9 | 45 / 36 / 15 |
| bias matched direction | 33.18 pp | 20.51 to 46.52 | 46 / 47 / 3 |
| dense survival vs raw | 23.96 pp | 2.08 to 45.14 | 35 / 49 / 12 |
| dense survival vs integer | 60.42 pp | 44.79 to 75.00 | 58 / 38 / 0 |
| dense survival vs ordered | 3.12 pp | −16.67 to 22.92 | 20 / 59 / 17 |
| dense survival vs bias | 22.92 pp | −1.04 to 45.14 | 38 / 42 / 16 |
| dense survival vs pair2 | −29.17 pp | −46.88 to −11.46 | 4 / 60 / 32 |
| dense survival vs pair3 | −33.33 pp | −50.00 to −17.71 | 1 / 62 / 33 |
| ranked survival over half | 2.08 pp | −13.54 to 17.71 | 50 / 0 / 46 |
| ranked breeders over duplicate | 4,390.6 | 3,074.7 to 5,667.1 | 53 / 43 / 0 |
| ranked matched direction | 45.75 pp | 32.20 to 59.20 | 53 / 43 / 0 |
| ranked survival vs raw | 10.42 pp | −12.50 to 32.64 | 31 / 44 / 21 |
| dense breeders over link cut | 5,261.7 | 3,859.3 to 6,628.0 | 68 / 19 / 9 |
| dense breeders over last-two reconstruction | −1,208.0 | −2,548.2 to 161.4 | 39 / 12 / 45 |
| dense breeders over selective drop | 4,733.5 | 3,219.0 to 6,248.2 | 63 / 25 / 8 |
| dense breeders, other vs food intervention | 4,121.4 | 2,630.3 to 5,593.4 | 59 / 24 / 13 |
| dense strict survival over half | −1.04 pp | −16.67 to 14.93 | 47 / 0 / 49 |
| dense strict breeders over duplicate | 3,841.6 | 2,564.7 to 5,112.2 | 49 / 47 / 0 |
| dense ongoing survival over half | −2.08 pp | −17.71 to 13.54 | 46 / 0 / 50 |
| dense ongoing breeders over duplicate | 3,365.0 | 2,211.6 to 4,522.0 | 48 / 48 / 0 |
