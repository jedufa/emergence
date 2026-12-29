# When does a bad meal justify changing a prediction?

29 December 2026 · [Frozen tests](PLAN.md) · [Physical results](results.json) · [Long-run calculation](THEORY.md)

**An extra bit helped when food could change between gaps. Charging
1/8 energy per tick erased the payoff.** This is a detached test of
manually specified policies. It uses no evolved samples.

The four-state switch changes both its food preference and its
prediction about gaps after any harmful meal. The **pending** rule
always fixes the preference but revises the gap prediction only if
there has been a gap since its previous meal or birth. A single bit
records that fact. The **parity** rule instead remembers whether the
count of such gaps is odd. Neither sees food quality on a rest or any
label explaining an outcome.

## Blind physical tests

Both independent panels used 2,048 new random tapes, each with four
hidden worlds and four equally weighted starting guesses per adaptive
rule. All 32,768 lives count. The independent unit is the tape.
Every life starts at 64 energy and has 48 scheduled first returns.
The action that kills a cell counts and every subsequent scheduled
return is missed. The tables count all 1,572,864 scheduled returns
per adaptive policy per panel. The food sign changes independently
before each signed offer with probability 1/32 and the gap rule
changes with probability 1/16 at each gap in the main comparison.

| Policy | First returns | Repeat returns | Mean net energy | Repeat energy | Deaths first / repeat |
|---|---:|---:|---:|---:|---:|
| Switch | 76.82% | 76.21% | 338.85 | 332.38 | 86 / 98 |
| Pending | 81.71% | 81.14% | 368.45 | 362.58 | 49 / 67 |
| Parity | 82.08% | 81.52% | 370.83 | 364.84 | 48 / 67 |
| Pending at 1/8 | 81.62% | 81.04% | 331.38 | 325.57 | 94 / 118 |
| Parity at 1/8 | 81.99% | 81.42% | 333.75 | 327.81 | 92 / 119 |
| Switch paying for an unused bit | 76.68% | 76.06% | 301.56 | 295.22 | 165 / 183 |

With free memory pending beat switch on both stated endpoints in
both panels. Compared with switch, pending missed 1,244 and 1,107
fewer scheduled opportunities but got 76,825 and 77,460 more right.
Against the best of 11 fixed rivals chosen separately by aggregate
endpoint, pending gained 31.00 and 30.44 percentage points and 178.46
and 174.57 energy. Parity slightly outperformed pending.

| Pending minus switch | Mean difference | Tape wins | Losses | Ties | Two-sided sign probability |
|---|---:|---:|---:|---:|---:|
| First, accuracy | +4.884 points | 1,855 | 125 | 68 | 2.31 × 10⁻³⁹⁵ |
| Repeat, accuracy | +4.925 points | 1,848 | 132 | 68 | 2.92 × 10⁻³⁸⁷ |
| First, energy | +29.60 | 1,843 | 163 | 42 | 3.27 × 10⁻³⁶⁰ |
| Repeat, energy | +30.20 | 1,840 | 186 | 22 | 6.38 × 10⁻³⁴² |

The exact paired test concerns directions among discordant tapes.
The [full results](results.json) include paired standard errors,
all fixed rivals, paid controls and losses. At 1/8, pending lost
7.47 and 6.82 energy to the free switch while still beating a switch
charged for unused memory by 29.82 and 30.35. Pricing is hypothetical.

## What created the gain?

On the first surviving harmful meal of each kind per life, reverse
only the pending controller's decision about changing the rule. Keep
the corrected preference. Compare actual payments on the next return
with those of the altered copy. The two paths agree up to that choice.
A gain of seven means gathering good food instead of resting. A gain of
nine means avoiding bad food. The converse outcomes count as harms.

| Gaps before loss | Helping / hurting first | Helping / hurting repeat | Mean energy effect on reached next choice, first / repeat |
|---|---:|---:|---:|
| None, before first meal | 8,074 / 8,074 | 8,086 / 8,086 | 0 / 0 |
| None, after a meal | 24,995 / 6,841 | 25,171 / 6,963 | +4.57 / +4.53 |
| Positive even | 7,956 / 11,534 | 8,295 / 11,535 | −1.43 / −1.29 |
| Odd | 23,259 / 9,455 | 23,183 / 9,513 | +3.37 / +3.34 |

All paths come from pending. The table shows effects of following
its actual decision. Before a first meal, always allowing a switch
simply swaps the two equally weighted starting guesses on losses
before any gap. The pooled physical scores are identical. In contrast,
losses during uninterrupted feeding after a meal reveal food changes
unrelated to gaps. Suppressing that update usually helped. Changing
the guess after positive even gap counts often hurt, consistent with
parity's small lead. These paired choices can overlap within a life
and cannot be summed as lifetime effects. Records also retain cases
with no later gap or death before the next return.

The whole-life physical account is exact. Each extra meal adds seven
before losses, each harmful meal subtracts sixteen from that balance,
and each live tick costs one before any fee. Free pending suffered
60,390 and 61,354 fewer harmful meals than switch. Those terms alone
contributed +29.49 and +29.96 per life. Different meal and tick counts
explain the remainder.

## When does this stop working?

The remaining comparisons are descriptive. Entries are first / repeat
mean differences. Every rate uses the same exogenous draws within
its panel. The fee columns use the free switch as reference.

| Food flip | Rule change | Free advantage, percentage points | Free energy | Charged energy |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 / 0 | 0 / 0 | −36.74 / −36.66 |
| 0 | 1/16 | 0 / 0 | 0 / 0 | −36.74 / −36.66 |
| 0 | 1/2 | 0 / 0 | 0 / 0 | −37.98 / −38.04 |
| 1/32 | 0 | +5.77 / +5.81 | +35.25 / +35.68 | −1.72 / −1.24 |
| 1/32 | 1/16 | +4.88 / +4.92 | +29.60 / +30.20 | −7.47 / −6.82 |
| 1/32 | 1/2 | +0.09 / +0.02 | +0.31 / +0.04 | −38.23 / −38.32 |

At zero noise there is no opportunity for a loss after another meal
without a gap. With fair rule resampling, no previous observations can
predict the next return. Death can lower scheduled accuracy below half.
The independent [stationary calculation](THEORY.md) explains the
trends and the crossover between the two extra-bit policies. A separate
post hoc state check finds eight reachable states after signed offers,
distinguishable by a current action, a blank and an action, or a common
loss then a blank and an action. This lower bound applies only to
implementing this precise pending policy on noisy histories.

## Reproduce

From the repository root with Python and g++ supporting C++17, run

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.caution
d=examples/research/duet/autopilot/lifetime/d2/colonies/shifts/caution
python3 -BS -m unittest "$m.test_caution"
python3 -BS -m "$m.panel" | cmp - "$d/results.json"
python3 -BS -m "$m.limit" | cmp - "$d/limit.json"
python3 -BS -m "$m.check" | cmp - "$d/check.json"
```

[panel.py](panel.py) supplies immutable cues and physical outcomes to
[assay.cpp](assay.cpp). In the output, p and q suffixes are numerators
over 32 and 16. The ready control starts with the pending bit set.
Energy totals use eighths. Fixed policies run four lives per tape.
[check.py](check.py) compares the first 16 tapes of each panel with the
[earlier driver](../trials/assay.cpp) for all unpriced controls and both
pending starts. Its [independent replay](check.json) checks pending with
and without fees and reruns the one-change copies from birth. The
experiments establish a tradeoff in one food and gap model. They
cannot establish that any population evolved this rule or that it is
optimal.
