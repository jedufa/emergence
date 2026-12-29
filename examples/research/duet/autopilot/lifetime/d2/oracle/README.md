# When should one loss reverse the preference?

[Plan](PLAN.md) · [Frozen machines](../confidence/selected.json) ·
[Exact calculations](benchmark.py) · [Supplement](supplement.py) ·
[Results](results.json)

**The best of the three frozen rules changes with the reversal rate.**
When reversal is frequent, a single disappointing gather should change
the preferred sign. At slower rates the expected cost of disregarding
earlier evidence grows. More available states alone do not guarantee
better transfer.

The [training study](../confidence/PLAN.md) used two fixed reversals.
Here the target starts fair and reverses with probability q independently
between consecutive offers over a 96-offer lifetime. It can reverse
zero or many times.
The middle case matches the mean run length of 32. Every cue is an
independent fair sign. Outcomes flip independently with probability 1/8.
Good gather, bad gather and rest pay +4, −8 and −1 including all costs.
There is no cap, death or price on memory.

| Reversal q | K = 1 | K = 2 | K = 3 | Best expected net using all evidence |
|---|---:|---:|---:|---:|
| 1/8 | −48.4200 | −66.1074 | −62.9821 | K = 1 exactly |
| 1/32 | −3.8616 | +8.9049 | +9.0056 | [10.482479, 10.482508] |
| 1/128 | +9.7946 | +42.7785 | +39.6050 | [43.781660, 43.781944] |

At 1/32, K = 3 exceeds K = 2 by about 0.101 but leaves about
1.477 units of expected energy available. At 1/128 the K = 2 rule
beats K = 3 by 3.174 and trails the benchmark by about 1.003.
These are returns of the original tables, without reoptimization.
K counts magnitudes, giving 2K signed states. The posterior benchmark
uses the supplemental bounds below. It applies only to agents that
designate exactly one cue sign to gather before every offer.

## Why the posterior benchmark is attainable in this class

Let T be the current target sign and m its conditional mean before
the cue. The designated sign s is chosen from the past. Gathering
occurs with probability 1/2 independently of T. On a gather, the cue
times the sign of energy change gives a signal y equal to T with
probability 7/8. Resting reveals no information about T. The known
designation together with the signal or erasure reconstructs the cue
and any observed outcome. Thus the information available for later
choices has the same law for every designation.

The conditional chance of a good gather given that a gather occurs
is (1 + 3sm/4)/2. Including rests, expected net for the next offer is

$$
-\frac32+\frac94 sm.
$$

Choosing the sign of m therefore maximizes total expected energy.
Either sign works at zero. The agent knows the hazard and noise
probabilities. No hidden target or future reversal enters its
decisions. Policies allowed to gather on both signs or neither could
change how much evidence they obtain.

## Why the smallest rule is optimal at q = 1/8

A gather updates m to (m + 3y/4)/(1 + 3my/4). A rest leaves it alone.
Prediction for the next offer multiplies the updated mean by 1 − 2q.
At q = 1/8, the prior starts at zero and the magnitude of every
subsequent predictive mean is at most 3/4. The last informative signal
therefore sets the posterior sign, or ties at zero. K = 1 starts
positive, keeps its sign while resting or after a gain, and reverses
after a failed gather. It implements a posterior majority throughout.

Let c be the expected product of designation and target. Initially
zero, it becomes 3c/8 + 9/32 on each step. Summing the resulting
returns over 96 offers gives the exact optimum

$$
-\frac{2421}{50}+\frac{81}{50}\left(\frac38\right)^{96}.
$$

## Planned bounds from recent observations

For a suffix of length k, use a fair starting prior for the lower
bound. For the upper bound reveal the target at the start of the
suffix. Conditional on that target, older observations cannot help.
For each of the first k+1 offers, use its entire available history
for both bounds. The later suffix distributions are stationary since
the initial target is fair. These are bounds on expected net energy,
without a sampling error term.

| q | Completed suffix | Unresolved pairs | Planned interval |
|---|---:|---:|---:|
| 1/8 | 32 | 2 | [−48.420000001, −48.419999999] |
| 1/32 | 13 | 49,649 | [10.341375, 10.619302] |
| 1/128 | 12 | 77,438 | [41.727397, 44.473744] |

To compute expected absolute posterior mean, sum the absolute
difference of positive and negative joint masses over observation
histories. For each history keep a row (u,v) of these signed
differences conditional on the two possible starting targets. Begin
with (1,−1). At a fair prior the contribution is |u+v|/2. Revealing
the initial target gives (|u|+|v|)/2.

With q = 1/d, prepend an observation to the history. First set
A = (d−1)u+v and B = u+(d−1)v. Then form the three rows (8A,8B),
(7A,B) and (A,7B), for erasure, positive and negative. The common
denominator grows by 16d. Once both coefficients have the same weak
sign the bounds coincide for every earlier prior. Aggregate these
branches exactly. Combine proportional rows and reflected signs.
At the two slower hazards, extending one more observation would
exceed the planned 100,000-pair cap.

## Supplemental bounds by convexity

This tighter calculation was added after examining the planned
intervals. It uses all 95 possible prior offers and groups rows by
decision threshold. A row with opposite signs can be written (a,−b)
with a,b positive. At starting probability p of a positive target,
its absolute contribution is

$$
(a+b)\left|p-\frac{b}{a+b}\right|.
$$

The reflected row has the complementary threshold. The observation
law is symmetric, so the two orientations can be processed together.
For each fixed p this expression is convex in the threshold at fixed
weight a+b. In each bin of width 1/4,096 replace the thresholds by
their weighted mean to obtain a lower bound. For an upper bound
split each weight between its adjacent grid endpoints, preserving the
mean. These inequalities hold for **every** starting prior. Prepending
an observation amounts to averaging the prior-dependent function over
the next predictive priors with nonnegative probabilities. It preserves
both inequalities. Repeating the compression therefore encloses the
whole history calculation. All row updates use integers with common
denominators. Reported interval endpoints are rounded outward.

## Reproduction

The finite machines propagate the joint state reduced by symmetry
to the signed weight times the target. For every offer the three
probability counts out of 16 are eight rests and either seven good
and one bad gather or the reverse. Apply the frozen update and then
the reversal hazard. Averaging over the last unobserved reversal has
no effect on the return. The [saved results](results.json) give exact
machine totals as numerator divided by two raised to the denominator
exponent, with decimal intervals for totals and gaps.

Run `python3 -BS -m examples.research.duet.autopilot.lifetime.d2.oracle.run`
and `python3 -BS -m unittest examples.research.duet.autopilot.lifetime.d2.oracle.test_oracle`
from the repository root. Tests include explicit hidden and visible
histories, direct cue and outcome propagation for every selected table,
coarse grid bounds, a completely unpredictable target and the analytic
fast-hazard case.
