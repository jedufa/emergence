# When one bad meal is not enough

29 December 2026 · [Roadmap](../../../../../../../../../ROADMAP.md#start-here) · [First plan](PLAN.md) · [Replication plan](repeat/PLAN.md) · [Complete life](life.csv) · [Controlled copies](resistance/README.md)

**A simulated cell experienced both a misleading meal and a real
change in the food supply during the same life. It gave its old
prediction one more chance. The next meal determined whether it
kept that prediction or changed it.** This is a rare example of an
evolved response to unreliable feedback. The cell used this strategy
only in a particular situation. It usually switched immediately in
other situations.

## The same animal, 45 ticks apart

A cell in colony 9300204 appeared at tick 261,325 of the continuation.
It made 160 choices, produced three offspring and was displaced by
another birth. We identified it after screening the endpoint draws.
Its family occupied ten of the final slots. We replayed the original
population, including mutations, competition and replacement. Every
recorded snapshot matched the original bytes.

The cell had learned to expect the paying scent to change after a
pause. In both episodes the previous food was negative, the pause
ended, and it gathered the positive scent and lost ten energy.
It was in the same internal state at each loss. Its body held 89
energy the first time and 83 the second. Energy level itself never
enters the decision table. The table sees the current cue, its own
state and, when updating, whether energy rose.

- **An exception.** At tick 261,374 the first payment was misleading.
  The cell kept its preference and ignored the negative scent on the
  next tick. That saved nine energy compared with reversing. At
  261,376 it tried positive again and gained six. It took positive
  again on the very next tick.
- **A lasting change.** At tick 261,419 the same first loss resulted
  from the rule changing. Keeping the preference cost seven on the
  next tick because negative food was now useful. At 261,421 it
  tried positive again and lost ten. It changed to negative and
  stopped expecting pauses to switch the paying food. It refused
  positive at 261,422, ate negative at 261,424, and still chose
  correctly after five empty ticks at 261,438 and 261,439.

At the first loss the two explanations are indistinguishable from
the cell's observation. At the second meal the result is informative.
In a [one-decision intervention](life.json), give the cell the state
it would have acquired from the opposite second payment. Leave its
actual energy and next offer alone. It now misses good food in the
first episode and gathers bad food in the second. The actual updates
were worth seven and nine energy respectively on those next choices.
These local effects cannot be added up as a lifetime fitness estimate.

## How frequently did the ability appear?

We began two separate sets of 256 colonies. Each started with 256
random duplicated tables. After 65,536 ticks of ordinary reproduction
and mutation, we copied every live population. Both copies had the
same allowance of eight states, the same mutation law per birth and
variable pauses. Both could experience real changes in the rule.
One also received a misleading payment on one eighth of first offers
after a pause, on average. Each copy then had 262,144 ticks. The
mistakes could either spoil a good meal or make bad food pay.
The cells were never told when this happened. Reproduction depended
on energy and competition. None of the test policies was seeded.

In the first set, 25 populations were lost before copying. The final
occupied counts were 226 clean and 224 exposed. In the second set 22
were lost before copying and 221 clean and 216 exposed survived.
Exposed colonies produced 19,644,565 and 19,249,091 fewer births.
They therefore had fewer actual mutation opportunities. Counting
births includes those that displace a living neighbor.

For the [paired test](ASSESSMENT.md), draw one final resident at
random per occupied population. Compare two copies of that resident
in a matched history. They can voluntarily take a harmful meal.
One world gives a misleading payment once. The other changes its
rule. Give each copy both cues to sample before the next pause.
Require every subsequent test decision to be correct in both worlds,
including after one and two more interruptions. The answers must
first differ, then agree, then differ again. No reproduction or
mutation occurs in these tests. Absent draws count as zero.

- [First set](results.json) — 1,166 clean and 1,774 exposed successes
  out of 16,384 assigned cases per arm. The difference was positive
  in 51 populations, negative in 28, tied in 177. The exact two-sided
  sign probability was 0.0128. At least one case passed in 48 clean
  and 71 exposed draws.
- [Replication](repeat/results.json) — 854 clean and 1,506 exposed
  successes. There were 50 improvements, 23 losses and 183 ties.
  The sign probability was 0.00212. At least one case passed in 39
  clean and 60 exposed draws. Two exposed draws passed all 64 cases.

Both passed the planned 0.025 test. The finer result is less general.
[Shuffling the offers and varying pause lengths](preference.json)
changed the totals to 589 versus 560 in the first set and 336 versus
713 in the second. The increase in total successes did not hold
consistently. The same two complete draws still passed all 64
shuffled cases. No attempt is made to generalize to a new cue family.

### Recovery differs from restraint

Among the 1,774 exposed successes in the first set, 1,762 immediately
reversed their preference after the loss. In the second set 1,466 of
1,506 did. They could recover by reversing again. The two exceptional
draws kept their preference in 16 of 64 cases each and reversed it
in the other 48. A hand-built immediate switch also passes every
regular case. A pass alone cannot establish resistance to bad evidence.

Silent or unrelated feedback and both reconstructions from only two
recent observations produced zero complete regular cases in both
sets. A sham preserved all scores. For each success we also replaced
the state of the changed-rule copy with its partner's state just
before the first scored choice, or just before the last pair of
choices. Either replacement erased that correct opposing choice.
This follows mechanically once two identical tables see identical
cues and state. It locates the necessary distinction and does not
by itself explain how it evolved.

### Did it pay?

On 64 new lives per draw with longer pauses, exposed draws gained
215,762 total energy over clean draws in the first set and 137,813
in the second. This amounts to 13.17 and 8.41 per assigned life.
The first comparison missed the threshold (123 wins, 90 losses,
43 ties, p = 0.0281). The second passed (127, 82, 47, p = 0.00226).
First-return accuracy actually fell in both sets. No evolved draw
beat the strongest of the five simple comparators on net energy.
The best comparator ignored every first outcome after a pause.
Storage and computation beyond ordinary action costs were unpriced.

In [crowded clonal tests](resistance/README.md) keeping the acquired
preference helped after isolated errors and hurt after real changes
in several subgroups. The overall effect on offspring varied.
The evidence supports a context-specific decision rule and a cost
of trusting it at the wrong time. A general advantage over simple
strategies, or selection specifically for that response, remains open.

## Reproduction and limits

[Commands and evidence](REPRODUCE.md) · [Physical histories](natural.json) · [Mechanism census](resistance/classes.json)

This is the experimental nonspatial D2 ecology on a CPU. The
[Science Pipeline measurements](../../../../../../experience/erg_memory/d2/withdrawal/README.md)
use separate archived and native populations. Neither architecture
is a substitute for the other. The repeated diagnostic
schedules give every controller the same opportunities. Related
organisms and repeated schedules do not create independent origins.
