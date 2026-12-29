# Can net energy alone select a useful one-bit rule?

29 December 2026 · [Immediate scent](../native/PLAN.md) ·
[Handwritten control](../../reference/README.md)

Give an isolated controller a binary scent, one initially zero private
bit and **only the sign of its own net change in energy** after making
a choice. The action bit is A[i] with i = 2 × state + positive cue,
one for gather, zero for rest. The next state is T[2i + gain], with
gain one for strictly increasing energy and zero otherwise. The
mapping from physical inputs to each output is unrestricted. A and
T are the four and eight low-order bits of two integers. The update
may infer its own action but receives no action or correctness label.
Compare all 4,096 codes. These include different encodings of the
same behavior. Some entries such as a net gain while resting are
unreachable.

Select by **total energy change only** across all training lifetimes.
Break ties by smallest A then T and report multiplicities. This is a
ledger, without death or caps. Count −1 per turn and another −1 for
gathering, with intake +6 or −6 upon gathering. Both costs and yields
are fixed for all policies. Acquired state is reset between lifetimes.
A positive cue or a negative cue pays, and that relation switches
twice. Use 16 training sequences of otherwise independent fair cue
bits in paired opposite polarities. Three phase lengths drawn per
sequence are 16 through 31 inclusive. Use distinct deterministic
training and evaluation schedules.

Compare the optimum to the best in each restricted class.

* Additive action (all truth tables except XOR and equivalence),
  with the full update table and the same number of bits.
* Update cannot use net gain, or cannot use the cue, or cannot
  use prior state. Apply these restrictions separately.
* Current action cannot use state, or cannot use cue.

Re-evaluate these fixed winners on 128 new sequences per condition
and both polarities. Use fair independent cues with lengths 11 to 47,
persistent cues with probability 0.85 of repetition, 10% and 25%
independently inverted harvests, and occasional nine-turn runs of a
fixed nonpositive feedback bit starting eight ticks into **each**
phase. Score against the underlying most profitable cue and report
net energy separately. The last condition masks feedback while
preserving physical intake. It does not force rest. Also test a
shuffled payoff stream independent of the visible cue and balanced
by the same opposite-polarity pairing. No selection on these results.

On the exact twelve-bit cube measure reachability of any training
optimum by single-bit changes. Count starts permitting strictly
improving paths, permitting neutral steps, and the share reaching
the top under uniformly chosen strictly improving neighbors. Record
one shortest path from all-zero code if accessible. Count encodings,
not biological or simulated origins. These are artificial instruction
bits and directed optimization. They are separate from allele changes
or natural selection in W32.

Predict a conditional optimum with energy above the best additive
policy, including on fresh fair sequences. Expect sensitivity to
unreliable feedback. Report counterexamples and the best restricted
competitor even if it matches the full table. For a subsequent native
test pass exactly the full and additive winners. No manually chosen
controller, mutation population, or production engine change.

**Duration clarification before evaluation.** A nine-tick mask after
eight ticks does not fit a phase shorter than 17. Draw mask phases
from 17 through 47. Other evaluation lengths remain 11 through 47.
The training winners are already fixed in [selected.json](selected.json).
