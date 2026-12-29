# The first misleading harvest can predict the next payoff

29 December 2026 · [Post hoc plan](PLAN.md) · [Native observations](../noisy/README.md) ·
[Exact sums](results.json) · [Calculation](masks.py)

**The small observed advantage of the more persistent rule reversed
when we averaged over placements of misleading outcomes.** Consecutive
errors made rapid switching substantially more useful. The difference
persisted with exactly eight errors per lifetime.

The one-level rule K1 follows the currently paying sign after a
gather. K2 sometimes tolerates a loss and continues to favor its
old sign. Each row gives the expected net energy change through death
or offer 60 for the same eight cue orders, both starting signs and
four archived bodies. Only the error positions vary. Each pairing
has equal weight.

| Error process | K1 | K2 | K2 minus K1 | K1 death rate | K2 death rate |
|---|---:|---:|---:|---:|---:|
| Independent 1/8 per offer | +54.333 | +52.062 | −2.271 | 1.557% | 0.995% |
| Independent 1/8 per pair | +73.824 | +53.853 | −19.971 | 0.197% | 1.212% |
| Exactly eight positions | +49.476 | +48.945 | −0.531 | 1.084% | 0.611% |
| Exactly four whole pairs | +69.600 | +50.214 | −19.387 | 0.061% | 0.584% |

The native energy differences per scheduled copy were +0.875 and
−20.172 on the realized independent and paired masks. The positive
result survives as an observation of those schedules. Its sign
does not generalize to the expected energy difference.
K2 reduced the chance of dying under independent errors despite
earning less energy on average. Neither objective alone describes
both consequences.

## Why a pair matters

Number offers starting at one. Reversals occur between pairs.
Under paired noise both members have the same currently paying
sign. A surviving K1 gather on the odd offer reveals this sign.
On a gain it keeps its preference and on a loss it reverses.
Either action on the next offer is then correct for the realized
payoff, even if the underlying long-term sign is the opposite.

With exactly four flipped pairs, K1 acted on this information
15.100 times per life and got every such response right. K2 was
right on 12.627 of 15.244 such opportunities on average. K1 earned
21.280 units on first positions and 48.320 on seconds. K2 earned
18.420 and 31.793 respectively. Second positions accounted for
about 85% of the energy gap. The mean advantage of K1 was positive
on all eight cue orders when averaged over paired masks. Under
eight freely placed errors it was positive on five.

## Exact accounting

At every offer, propagate integer path weights over balance, signed
preference, errors already assigned and any pending second half of a
pair. Count each event once for every possible continuation, including
assignments after death. Remove the dead prefix before the next
decision. The sum of signed energy changes equals the difference
between initial and final balances for every aggregate.

For unrestricted noise the denominator per case is 8 raised to the
number of independent draws. For fixed totals use 2,558,620,845
sets of eight positions or 27,405 sets of four pairs per case. The
[tests](test_clusters.py) compare full short lifetimes with direct
enumeration, including lethal offers, and check the paired identity.

Run `python3 -BS -m examples.research.duet.autopilot.lifetime.d2.clusters.run`.
This recomputes expectations from the public reconstruction of
the original site, health and charges. The masks cover unobserved
alternatives. They are neither new native observations nor new
evolutionary origins.
