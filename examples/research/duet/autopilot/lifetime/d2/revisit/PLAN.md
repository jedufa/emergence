# Will a controller pay to find out if a previously bad offer has changed?

29 December 2026 · [Context routing](../routing/README.md)

A fixed partition earned energy under its training relation but lost
energy on both changes of pairing. Try a deliberately different
inductive bias. Supply an identical private register for each of the
four symbols. Neither symbol identity nor the other registers enter
the decision. Only the addressed state and the subsequent net gain
can enter its update. This supplies a way to avoid interference,
but takes away direct evidence from other symbols about whether a
refused offer has changed. There is no global clock, switch notice,
countdown, forced sample, reward label or explicit exploration bonus.

## Fit by energy only

Use exactly the previous 32 training tapes, initial states zero.
Each symbol has its own K-state register. One shared rule maps a
state to rest or gather and chooses its own next state after gain or
non-gain. Unvisited registers are unchanged. Compare K from one
through five. At each state there are K rest specifications and
K squared gather specifications, ignoring impossible gains on rest.
Enumerate every combination including unreachable states. Use rest
digits 0 through K−1 for the next state after resting, then gather
digits K + K × next_on_loss + next_on_gain. State zero uses the
least significant digit. Select highest energy, then smallest code
at each K. Report ties, reachable states and behavior after a costly
sample. Larger K has more possibilities and no storage charge in
this ledger. Freeze every winning rule before evaluation.

## Blind transfer and tests

Retain every one of the five existing routing tests, including the
two changed pairings. Their earlier outcomes informed this design.
Add three previously unused tests of four unrelated offers. Draw
64 new tapes per regime, 48 visits per symbol in shuffled four-symbol
packets, each starting mapping among all 16 binary masks. Each
symbol changes independently at its own visit counts. In the slow
regime draw the first and second durations separately from 12 to 19.
For fast draw every successive duration from 3 to 7, reversing until
the tape ends. In stationary keep the initial mapping throughout.
Do not filter the all-good or all-bad assignments.

Record return, actions, hits, incorrect gathers and missed positive
offers. After bad-to-good changes count first reacquisition by the
end of the phase and its delay in visits to the same symbol. Compare
with never gathering that symbol again after a non-gain, gathering
unconditionally, resting unconditionally, and retrying after one,
two, three or four refusals following a bad sample. Use these as
simple reference rules, not as selection seeds. Check whether any
matches the learned action sequence. For each selected rule force
gain to zero in its update without changing actual intake. Separately
share a single register to remove the addressing advantage. Report
average and grouped differences against the best fixed-delay rule,
including when a simpler rule ties or wins. Keep scheduled-offer and
event denominators separate.

Predict some selected controller will revisit after a costly gather
and improve return over permanent refusal in the slow regime. Predict
that at least one frozen K earns positive net on both changed routing
pairings. A failure is an informative outcome. Pay explicitly for
all probes and false starts. With deterministic returns these tests
cannot distinguish learned information-seeking intent from a simple
retry schedule. Evidence concerns selection among artificial finite
rules. No native population, long-term evolution, plastic synapse
or new architecture in production is implied.
