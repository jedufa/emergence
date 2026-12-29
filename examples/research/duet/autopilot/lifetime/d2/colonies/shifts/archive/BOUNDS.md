# When does the controller need another state?

[Original paired screen](PLAN.md) · [Independent change](SPECIFICITY.md)
· [Constructive controls](capacity.py) · [Measured checks](controls.json)

**Four states suffice for the paired screen, six are necessary and
sufficient with an independent sign change, and eight suffice to revise
the rule in either direction.** The eight-state lower bound below needs
a further specific requirement. These are deterministic memory bounds
for perfect responses on prescribed histories. They do not measure
the states required for useful average behavior in a living population.

Assume reset at birth, no clock, no other memory or direct physiological
inputs, and exactly the colony controller's observations. The choice
reads only the private state and current offer. The update reads those
two values and whether energy rose. A signed block consists of six
alternating offers with one common paying sign. Require voluntary
positive sampling and the prescribed choices in every tested context.
Blank periods cost energy. At a blank the controller must rest. The
lower bounds need only **one** blank between blocks. When comparing
states, future probing cannot change the prior history. The same
private state given the same subsequent offers, payoffs and survival
must produce the same choices. An organism with other channels, such
as elapsed time, is outside this argument.

## Four

Write c for the current preferred sign and m for the effect of a gap.
Use +1 for preserving the sign and −1 for reversing it. Immediately
before the second gap, each of the four combinations (c,m) must be
reachable. Presenting the two signed cues on separate copies reveals c.
Doing that after one blank reveals c times m. No two combinations can
share one state. With exactly four states, all must be able to rest
on a blank. There must be two rows preferring either sign. Applying
the test gap to each row must produce all four pairs of pre-gap and
post-gap preferences. This is the fast necessary check in [probe.py](probe.py).

A four-state witness toggles both its preferred sign and mode on a
harmful harvest. A blank toggles preference only in reversing mode.
It passes the two, three and four single-blank tests. It fails when
there is an independent change in which sign pays.

## Six

Now require a perfect response also after an additional signed block
with independently chosen payer y, without a gap before that block.
Each of the four pre-gap states must produce preference y times m
after the block and the test gap. Thus two otherwise identical
continuations with payers −1 and +1 give **opposite** preferences.

Consider instead the two states reached immediately after the first
gap when the first block paid x, for x equal to −1 or +1. The next
six-offer block can pay either y. The rule to learn depends on
whether y equals x. So after the block and one more blank the
preference must be **x for both continuations**. These two states
differ from each other and cannot coincide with any of the four above.
That gives six. This proof uses only presenting the same cue order
for each common continuation and allowing both possible payers.

A sufficient controller starts expecting reversal. A blank flips its
preference once and puts it into a pending mode. Further blanks and
rests preserve this state. A good signed harvest confirms reversal.
A bad signed harvest corrects the preference and enters stable mode.
Stable mode ignores blanks. In a normal signed block a bad harvest
corrects preference alone. Thus either sign can be acquired on an
ordinary block without losing the gap rule. This version cannot
leave stable mode.

## Eight with renewed acquisition

Strengthen the requirement. From **each** of the four pre-gap situations,
probe the immediate prediction after a blank. Then let a new block pay
either y. After observing the consequences, require the following gap
to be treated according to whether the last gap preserved or reversed
the sign, including when that contradicts the previous rule. This is
a targeted architectural check beyond the original archive experiment.

Four separate post-gap states now follow. They must reveal c times m
immediately and c after either continuation. Different c values differ
on the continuations. For fixed c the two modes differ immediately.
All four differ from the pre-gap states by the same continuation
argument as above. Eight states are therefore necessary. The witness
adds a pending state for each stable preference. The first signed
harvest after a gap now confirms the mode or corrects both sign and
mode in either direction.

## Verification

The [capacity reader](capacity.py) constructs both larger machines from
the same threshold action rows and energy-rise update interface. It
checks every first sign, cue order and outcome and follows every blank
run to state repetition. Closure is over alternating six-offer blocks,
with or without gaps, in the specified fixed or revisable environments.
Arbitrarily long histories concern the decision rule only. A physical
cell can die long before those histories finish.

The recorded four-value signatures are the current preference, the
preference after a blank, then the preferences after each of the two
possible signed blocks followed by a blank. The reference controls
were never entered into evolution. In the separate stable-then-reversing
example the first block pays positive, the second is still positive
and the third becomes negative. At the next blank the six-state example
keeps negative. The eight-state example correctly predicts positive.
