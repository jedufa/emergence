# How much evidence does a small memory leave unused?

29 December 2026 · [Fixed-phase selection](../confidence/PLAN.md)

Evaluate the three selected symmetric tables unchanged under a
**different transfer law**. Use 96 independent fair cue signs.
The hidden paying sign starts fair and reverses independently with
probability 1/32 between consecutive offers. Repeat with 1/8 and
1/128. Food outcomes flip independently with probability 1/8.
Retain the original costs, no caps, no deaths, and no storage fee.
Use exact probability calculations without generating populations
or selecting any further controllers.

## Comparison class

Before each cue the agent designates exactly one sign to gather.
It can use its full history and the specified probabilities. It
gets no target, reversal flag, clock warning or feedback on rested
food. Resting erases the observation. On a gather, cue times the
sign of energy change gives a noisy target observation. In this
class the distribution of erasures and observations given the target
is independent of the designation. Therefore the posterior majority
sign maximizes both immediate and total expected net energy.

Calculate rigorous lower and upper bounds on this optimum. The
lower policy uses a finite suffix with a fair starting prior.
The upper bound reveals the target at the start of each suffix,
which screens off older evidence. Sum over erasures and both
possible observations by exact integer likelihood recursion.
Extend suffixes backwards, dropping branches once every starting
prior yields the same optimal action or a tie. Use at most 32
prior offers and 100,000 distinct unresolved coefficient pairs
per depth after combining proportional rows and sign reflections.
Use the last completed depth at the cap and report the gap. Use
all available earlier observations exactly for shorter histories.

Independently propagate each frozen table over its magnitude and
agreement with the hidden sign. Report expected energy for all
three K values, the posterior interval and the implied gaps at each
hazard. Check the bounds against short direct histories and verify
the finite-state propagation by explicit cue and outcome enumeration.
No transfer return will change the selected tables. The comparison
is restricted to designating one sign. It cannot establish an
optimum for strategies that choose to gather both signs or neither.
