# Does an interruption select for persistent state?

[Binary search](../bit/README.md) · 29 December 2026

The two-cue optimum can reconstruct the next state using just the
last cue and whether energy rose. It can appear to retain information
without passing anything through intervening uninformative events.
Test the simplest counterexample by adding a third observed value,
zero, on which a gather always incurs the same loss as bad food.
Every action, including rest, has the same costs as before. No time,
mapping, switch, cue quality or correctness signal is available to
a controller.

## Direct selection

For current cue −1, 0, +1 and bit initially zero, use action bit
i = 3 × state + 1 + cue of A, then update from bit 2i + gain of T.
Here gain means strictly increasing energy after the action.
Gather and rest are the only possible actions. Enumerate all 64
action tables and 4,096 updates. For subsequent native replay allow
only action rows separately implementable by a constant and a linear
scent weight. Either direction is allowed for each state. Report
the unrestricted optimum as a check. Compare the following subsets.

* Full. Any of the 36 row-monotone actions, any transition.
* Additive. Both rows monotone in the same direction. On three cues
  this permits a shared slope with separate intercepts.
* One step. Full action but transition ignores the prior state.
* No sign of gain. Full action but transition ignores feedback.
* No cue in update. Full action but transition uses only prior state
  and feedback.

Use the same energy ledger as in the binary test. Rank only by
total net across 16 new schedules in paired opposite polarities.
Draw three independent phase sizes of 16 through 31 informative
choices, with independent fair cues. The good sign switches twice.
After a random informative position from four through the phase
size minus four, insert a run of one through eight zero cues,
once per phase. Select the smallest A then smallest T among ties.
Freeze full, additive and one-step tables before physical tests.
Exhaustively check the training landscape, including whether every
tied full optimum must preserve state when resting at zero.

## Generalization and accessibility

Use 128 new paired schedules, 24 independent fair sign cues per phase.
Place zero cues between the two halves of each phase. Vary only the
interruption length among 0, 1, 4, 12, 32 and 64. Use the same
informative signs and payoffs across lengths. Keep a charged-energy
total including all interruption ticks. Record correct actions on the
sign cues, the first post-gap choices and how many improve or worsen
when state is cleared to zero at the end of each pause. Report the
frozen rules without retuning. Long interruptions can cost more than
any controller can earn. Keep benefit relative to the other policies
separate from positive net energy. These are imposed ledgers, with
no death process.

Translate every binary code into a table with the same actions and
updates on the two signs and all four zero-cue transition bits and
two zero-cue action bits initially zero. Some translations need two
signs gathering in one row with a rest in between. Exclude those
from the row-monotone landscape and report their count. Compute
strict and weak uphill reachability of a full optimum via single
edits among legal codes. Explicitly show a shortest allowed path
from the selected binary optimum and from blank when possible.

Predict the best full rule earns more than both additive and one-step
rules in training. In interrupted transfer predict higher first
post-gap correctness than the one-step rule at every positive gap
length and loss on clearing its state. A tie rejects a strict
prediction. Report high-performing alternatives and all null results.
This diagnoses computation and accessibility in a finite artificial
language. It does not introduce new W32 mutation operators or run an
evolving population.
