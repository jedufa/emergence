# The history bit beats a clock in a mix of stable and changing worlds

[Plan](PLAN.md) · [Frozen sampling rules](../patience/selected.json) ·
[Exact expectations](results.json) · [Calculation](model.py)

A previous success changes how long the selected controller waits
after a subsequent loss. Could the same benefit come from waiting
a long time early in life and a short time later?

With **96 offers**, the history-dependent rule earned an expected
**46.746** units under the original equal mixture. The best
single-switch age rule earned **41.346** even when it could choose
its initial wait. The best fixed clock earned **41.232**. Each
number includes all refusals and bad probes. The history rule can
pay an extra 0.05625 units per turn before tying the age rule.
At 24 offers the age rule already achieves the full return.

| Offers | History rule | One-step update | Best fixed clock | Best single age switch |
|---:|---:|---:|---:|---:|
| 24 | 12.300 | 11.488 | 11.220 | 12.300 |
| 48 | 22.915 | 21.577 | 21.603 | 21.699 |
| 72 | 34.002 | 31.847 | 30.746 | 31.994 |
| 96 | 46.746 | 41.991 | 41.232 | 41.346 |

History and one-step rules were chosen on earlier realized tapes.
The comparators here were optimized on the exact distribution,
without seeing any particular test history. The fixed family has
1,728 choices of initial, gain and loss waits. The single-switch
family retries immediately after gains, and can choose separate
waits after losses before and after a fixed age. At 96 turns it
includes 13,968 schedules with immediate first gather and 167,616
with arbitrary initial wait, counting duplicates. The optimum
gathers at the first opportunity and uses six refusals after loss
in the first 87 offers and five thereafter. It wins no advantage
by changing the first wait. This is a restricted set of clocks.
A more flexible age program might do better.

## When does the conclusion reverse?

| 96-turn regime | History rule | One-step | Frozen no-bit | Pooled age winner |
|---|---:|---:|---:|---:|
| Stationary | +123.000 | +88.000 | +95.000 | +95.000 |
| Slow | +44.854 | +55.408 | +46.440 | +46.353 |
| Fast | −27.616 | −17.436 | −17.743 | −17.315 |

Every detector sees the same first outcome distribution. On a
loss following an earlier success, permanent stationarity is ruled
out under this model. On losses alone it remains possible.
The history rule wastes fewer probes in stationary worlds. It
also delays revisiting good opportunities in changing worlds.
It loses on slow and fast separately.

Keep slow and fast equally likely within the changing fraction.
The expected advantage over the frozen no-bit rule changes sign
at **16.986% stationary**. Against the frozen one-step update the
corresponding post hoc crossover is 22.851%. Against a newly
optimized age rule the advantage is not monotone. History loses
with no stationary cases, wins at the equal mixture, then loses
again with 80% stationary. No claim is made for unseen reward or
duration processes.

## Exact checks

The backward calculation skips declined offers, computes continuation
from each hidden quality and residual phase duration, and subtracts
one unit per scheduled offer. The policy sees neither of those
hidden variables. For each law, D is the number of possible phase
durations. Scaled integer transition counts use the common denominator
2 × D^(n+1) for horizon n. The age search reuses the continuation
after the switch. Every comparison and tie count uses integers,
with rounding only when reporting. The independent forward ledger
moves one offer at a time and exactly matches every selected policy's
return in each regime. The [tests](test_horizon.py) include a direct
short enumeration and both age boundaries.

Run `python3 -BS -m examples.research.duet.autopilot.lifetime.d2.horizon.run`.
This recomputes all clock optima, the primary comparison and eleven
mixtures. The [results](results.json) retain fractions by regime.
These are expectations for a finite statistical model without death,
separate from native bodies and ecological evolution.
