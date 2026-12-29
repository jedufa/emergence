# Does confidence help when a harvest misleads?

29 December 2026 · [Plan](PLAN.md) · [Frozen tables](../confidence/selected.json) ·
[Roadmap D2](../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime)

**Two confidence levels earned 56 more energy units than one under
independent errors, but 1,291 fewer under paired errors.** Both
registered predictions held on these schedules. The independent
margin was small and changed sign across schedules. After reversals,
the two-level rule was slower to recover but made more correct
decisions late in the phase.

## Decisions and settlement

Each row covers four historical bodies, eight schedules and both
starting preferences. All 64 copies had 60 scheduled opportunities.
A latent hit means gathering the sign favored in that phase or
resting on its opposite. A realized hit means gathering when the
actual harvest would pay or resting when it would hurt. Only
gathering reveals the effect on energy. Both counts retain all
3,840 scheduled positions, with unreached choices scored as misses.

| Errors | Rule | Live offers | Latent hits | Realized hits | Good gathers | Bad gathers | Net | Survivors |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Independent | K1 | 3,840 | 3,152 | 2,776 | 1,400 | 544 | +3,144 | 64 |
| Independent | K2 | 3,840 | 3,184 | 2,792 | 1,428 | 556 | +3,200 | 64 |
| Independent | K3 | 3,840 | 3,204 | 2,820 | 1,440 | 540 | +3,372 | 64 |
| Independent | Coin | 3,402 | 1,701 | 1,720 | 958 | 866 | −1,316 | 44 |
| Bursts | K1 | 3,840 | 3,104 | 2,992 | 1,512 | 440 | +4,432 | 64 |
| Bursts | K2 | 3,822 | 3,099 | 2,773 | 1,419 | 558 | +3,141 | 63 |
| Bursts | K3 | 3,822 | 3,107 | 2,773 | 1,419 | 558 | +3,141 | 63 |
| Bursts | Coin | 3,578 | 1,789 | 1,800 | 968 | 882 | −1,378 | 46 |

K2 with its magnitude collapsed to one reproduced K1 physically on
every choice. At magnitude one, K2 reverses sign after a loss and
preserves sign after a gain. Clearing its strength therefore gives
exactly the K1 transitions. Sham reproduced K2. In the coin control
quality was unrelated to the target. Opposite targets had identical
paths, so exactly half the reached choices matched the latent sign.

A good gather netted five and a bad one lost seven before ordinary
upkeep. Each informative arm paid 48 upkeep units per regime. K2
made 28 extra good and 12 extra bad gathers under independent errors.
Under bursts it made 93 fewer good and 118 more bad gathers. One
K2 copy exhausted its energy with 18 offers left. K3 and sham also
lost one copy each. All 41 deaths across the six arms and both
regimes were from energy depletion.

## Timing around reversals

Each phase has 1,280 scheduled opportunities per rule. Cells show
latent hits and net energy. The last two columns count latent hits
out of 640 across the first or last five offers of phases 2 and 3.

| Errors | Rule | Phase 1 | Phase 2 | Phase 3 | First five | Last five |
|---|---|---:|---:|---:|---:|---:|
| Independent | K1 | 1,104 / +1,280 | 976 / +872 | 1,072 / +992 | 396 | 540 |
| Independent | K2 | 1,208 / +1,816 | 952 / +600 | 1,024 / +784 | 188 | 608 |
| Independent | K3 | 1,208 / +1,816 | 960 / +648 | 1,036 / +908 | 192 | 604 |
| Bursts | K1 | 1,060 / +1,404 | 1,044 / +1,412 | 1,000 / +1,616 | 392 | 576 |
| Bursts | K2 | 1,144 / +1,424 | 1,004 / +884 | 951 / +833 | 201 | 632 |
| Bursts | K3 | 1,144 / +1,424 | 1,008 / +912 | 955 / +805 | 209 | 632 |

K2 earned its independent advantage in phase 1. Its initial lead
of 536 shrank by 272 and 208 after the two changes. Under bursts
its phase margins were +20, −528 and −783.

## How consistent was the result?

The masks changed only the quality of gathering. Each independent
offer or disjoint burst pair had a one-in-eight chance of reversal.
Realized rates differed. Across 480 unique offers per mechanism,
**68** were flipped independently and **66** in bursts. The same
cues appeared in both regimes. These schedules differ in the
locations and numbers of flips as well as clustering.

| Schedule | Independent flips | Independent K2 − K1 | Burst flips | Burst K2 − K1 |
|---|---:|---:|---:|---:|
| 0 | 11 | −84 | 8 | −136 |
| 1 | 11 | −140 | 10 | −164 |
| 2 | 7 | +72 | 10 | −307 |
| 3 | 6 | 0 | 10 | −36 |
| 4 | 8 | +48 | 8 | −152 |
| 5 | 7 | +144 | 8 | −104 |
| 6 | 9 | −20 | 4 | −180 |
| 7 | 9 | +36 | 8 | −212 |

K2 beat K1 in 40 of 64 independent cases and lost 24. Under bursts
it tied four and lost 60. Each body contributed +14 independently.
Burst margins in archive order were −315, −346, −315 and −315.
The four bodies reused the same tapes. These observations concern
supplied tables under physical costs. They do not measure evolutionary
accessibility, population fitness or an expected effect over all tapes.

## Checks and reproduction

Both historical CPU builds agreed byte for byte on 45,326 live
choices from 768 disposable copies. The [observer](readout.cpp)
retains the original stock, hazards, upkeep and death order, and
expresses the signed readout only on isolated copies. The
[audit](audit.py) checks historical entries, calibration, all seven
scores, hidden updates, interventions and agreement until the first
different intake. The [public calculation](ledger.py) uses the
earlier records' common fees and health on the same site. It stops
at each terminal choice. Only survivors update after a gather.

[Phase totals](totals.csv) include controls and accounting.
[Paired comparisons](pairs.csv) subtract each comparator from K2.
Body zero pools bodies and tape −1 pools schedules. The paired
first and last windows use only phases following a reversal.
[Receipts](results.json) pin the plan, selection, schedules,
readout, two builds, observations and aggregate files.

Run at the checkout root. The first two commands use only public
inputs. The remaining commands verify private native observations
from fresh disposable builds outside the checkout.

```sh
p=examples.research.duet.autopilot.lifetime.d2.noisy
python3 -BS -m unittest "$p.test_noisy"
python3 -BS -m "$p.run"
work=$(mktemp -d)
python3 -BS -m "$p.native" --work "$work"
python3 -BS -m "$p.run" --work "$work"
```
