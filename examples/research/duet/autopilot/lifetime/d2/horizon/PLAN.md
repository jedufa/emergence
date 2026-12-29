# Does a change of pace require knowing the past, or just knowing the time?

29 December 2026 · [Prior sampling rules](../patience/PLAN.md)

The best trained policy waits 16 appearances after a loss until it
has experienced a gain, then waits six. Its advantage over the best
fixed retry interval was concentrated on stationary tapes.
This follow-up is informed by that result. Test how much of the
advantage could be explained by elapsed time alone.

Use expectations over the actual stochastic model, independent of
any finite realized tape. At turn one choose good or bad equally.
Stationary never switches. Slow repeatedly draws independent phase
durations 12 through 19 uniformly. Fast uses 3 through 7. Average the
three regimes equally in the primary comparison. Keep the prior
ledger and no mortality. Check horizons 24, 48, 72 and 96. Truncate
on time without paying for unused scheduled waits.

For each horizon, evaluate the frozen unrestricted, one-step and
no-bit rules and the retry-three rule. Independently search every
one of the 1,728 constant-clock policies under the exact model.
Also grant a strong age control. Let it gather on the first turn and
immediately after a gain. At a loss let it choose one delay before a
fixed age and another afterward. Optimize all 12 × 12 pairs and
every switch age 0 through the final horizon, in the same delay
alphabet as the frozen rule. It has access to absolute time.
As a further check allow one age transition in either direction
between two arbitrary policies using the same loss delays with a
shared initial wait selected from all 12, if feasible. Optimize
against expected return at each horizon. Do not select separately
by realized hidden regime for the main comparisons. The full rule
remains frozen even if tuning could improve it.

Use a finite backward calculation on the hidden quality and residual
duration to price a future observation. Validate winners by a forward
calculation using integer masses with a shared denominator. Require
agreement of the expected returns for all three regimes separately.
For the age control record ties and the smallest winning switch age,
then the smaller first and second waits. Report a conservative upper
bound for all age policies in the event of a numerical near-tie.
Repeat the 96-turn comparison as the stationary fraction varies from
zero to one, with equal shares of slow and fast among the remainder.
Check an all-changing control and the tipping point against the
frozen no-bit rule. A win at one mixture does not imply dominance
at every mixture.

Prediction. At the primary mixture and horizon 96, the frozen
history-dependent rule earns more than the strongest constant clock.
The age-only comparison could close that gap. Report both, with
counterexamples, per-turn margins and the known benefit of an
individual loss after a previously observed gain. The comparison
is restricted to the specified timing families. It cannot certify
a globally optimal controller.
