# What is one meal worth?

[Packet ecology](../PLAN.md) · [State proof](STATES.md) · [Exact values](value.json)

**In the fair T1 ecology, an animal can get at most 87.5% of middle
decisions right on average and earn 15.5 net energy per packet.**
The four-state controller 888216714664446246 achieves both limits.
It gathers the first middle offer. If it is harmful, the animal
skips the next three middle offers. Otherwise it keeps gathering.
It always takes positives and skips negatives. This behavior needs
no visible packet boundary. Testing at the first opportunity means
exactly three middle offers remain whenever the test fails.

This is a mathematical control prompted by an observed controller.
Take a fixed number of complete packets. Exclude death, division,
replacement, energy caps and hardware fees. Count the colony payments
including upkeep and gathering. The result concerns mean return in
that model. Lives ending early and reproductive success are separate
questions.

## Why sample when the first meal loses energy?

A packet shuffles two negative, four middle and two positive offers
independently of its hidden sign. All four middles have the same
quality. Under fair resampling each packet's sign is an independent
fair bit. The extremes reveal nothing about it. A rest always loses
one energy and reveals nothing. A gather changes energy by +6 or −10,
so its rise flag reveals quality.

The best extreme choices earn 10 together. Always resting on the
middle then leaves 6 net. The first middle gather averages −2,
one unit worse than resting. But each of the three remaining
opportunities now earns seven extra units in the paying case and
costs nothing extra in the harmful case. The expected benefit is
3 × 3.5 = 10.5, less one for testing. That gains **9.5 per packet**
over skipping every middle. The paying packet earns 34 and the
harmful packet loses three, averaging 15.5 or 31/16 per tick.

The first decision is right half the time, the next three can all
be correct. This yields 3.5 of four middle offers and 7.5 of eight
offers overall. Perfect foreknowledge would avoid the harmful test
and earn 20 per packet. Its advantage of 4.5 is the cost of having
to learn before acting on reliable evidence.

## Give the benchmark every cue in advance

Even a controller told the whole cue order and all previous packet
signs gets no new evidence about the current sign until a middle
harvest. Fix those inputs and any independent random tape. The
position of its first middle harvest must be identical in the two
possible worlds. Once it gathers, allow perfect use of the answer.
This yields exact upper bounds conditional on the first attempt.

| First middle gathered | Expected packet net | Expected correct middles |
|---|---:|---:|
| First | 15.5 | 3.5 |
| Second | 12 | 3 |
| Third | 8.5 | 2.5 |
| Fourth | 5 | 2 |
| None | 6 | 2 |

Testing on the fourth offer alone loses energy because no later
choice can benefit. Any extreme errors or failures to act on a
known outcome make the appropriate bound worse. Giving the controller
a clock does not improve the fair-packet ceiling.

[The executable check](value.py) solves each of the 420 possible
orders by backward induction. It also enumerates all 32,768 binary
decision trees on the previous middle rise flags. These cover every
deterministic policy after fixing the other inputs as above. The
trees yield 86 distinct pairs of action histories. For both
objectives only gathering every good middle and only the first
harmful one achieves equality.

## What if packets tend to stay the same?

Let p be the probability that the middle pays before obtaining
evidence. Relative to never gathering, sampling first gains
37p − 9 energy and 5p − 1 correct middles in expectation. Delaying
until position j instead loses 7p(j − 1) energy and p(j − 1) correct
choices relative to testing first. Thus testing first is strictly
best on this packet for energy above p = 9/37 and for accuracy
above p = 1/5.

At the persistent change chance of 1/4, an observer told the previous
true sign faces p = 1/4 or p = 3/4. Even at p = 1/4 the first test
gains a quarter unit over skipping all four. The observer sees the
previous truth for free at each new packet, so no choice can buy
an additional future advantage over this benchmark. The four-state
rule matches its decisions without that information. With a fair
initial sign the two previous signs remain equally frequent in
expectation. **The same average limits hold at this persistence.**
The one-packet thresholds alone cannot settle other hazards where
learning the current sign can help in later packets.

## A schedule where the ceiling does not apply

The [EIMF transfers](../PLAN.md) instead have two reversals and
each phase lasts at least two packets. In this separate
[scope check](boundary.py), a controller using packet timing can
learn that an entire upcoming packet is harmful. Sample normally
until the first observed harmful packet at birth or after observing
a paying packet. Skip every middle in the following packet, then
resume testing. The hidden phase labels never enter choice.

| T1 rule | Initial correct | First change | Second change | Total net |
|---|---:|---:|---:|---:|
| Four-state controller | 1,463 / 1,672 | 1,673 / 1,912 | 896 / 1,024 | 17,856 |
| Exploit only the initial two-packet guarantee | 1,527 / 1,672 | 1,673 / 1,912 | 896 / 1,024 | 18,432 |
| Exploit the guarantee at every phase start | 1,527 / 1,672 | 1,737 / 1,912 | 960 / 1,024 | 19,584 |

In each phase 64 of the 128 lives can avoid one harmful gather,
saving nine units each. [All three replays](boundary.json) retain
the physical payments, with no deaths. This demonstrates that the
trial schedule admits a stronger solution. It gives no claim of
optimality on those schedules or of an evolved clock.

## Reproduce from the repository root

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.middle.limit
d=examples/research/duet/autopilot/lifetime/d2/colonies/shifts/middle/limit
python3 -BS -m unittest "$m.test_limit"
python3 -BS -m "$m.value" | cmp - "$d/value.json"
python3 -BS -m "$m.states" | cmp - "$d/states.json"
python3 -BS -m "$m.boundary" | cmp - "$d/boundary.json"
```
