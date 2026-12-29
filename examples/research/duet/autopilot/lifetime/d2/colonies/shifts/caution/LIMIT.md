# Additional mathematical diagnostic

Before reading the [physical panels](PLAN.md), supplement them with
stationary rates in a different idealization. This is separate from the
frozen statistical tests. No terminal horizon, birth, replacement, energy
cutoff or initial orientation penalty. Include each upkeep and gathering
payment. Let the independent chance of a gap after a signed offer be 1/5,
including at the start, and use the panel rates. Compare the long-run
first-return accuracy, signed accuracy and energy per tick of switch,
pending and parity. Compute the maximum extra per-tick fee pending
can pay to tie the free switch in this idealization. Check each exact
result against a finite-state stationary calculation.

Between meals the preference can only change at a gap. A meal always
corrects it. The next meal arrives after a geometric number of signed
offers with probability 1/2 at each one. Thus one may propagate the
mean agreement of the guessed rule with the hidden rule at successive
meals. The effect of an odd count of gaps is shared across the three
policies. On zero gaps, protecting the rule estimate from unrelated food
changes should help. On positive even counts, parity protects it despite
intervening gaps and pending does not. This comparison can have either
sign, since a rule may itself have changed. Check those expectations at
the full panel rate grid. No separate rate search or tuning.
