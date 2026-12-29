# A pause can erase the distinction in one tick

**Follow-up on individual survival.** The negative counts from 4,096
lives below describe one sample. [Probability propagation and a larger
repeat](delay_audit/README.md) both give a small survival advantage to
keeping the distinction under the original conditions. The sign changes
when the hidden rule can move during the pause.

[Delay protocol](PAUSES.md) · [Every history](pauses.csv) · [Summary](pauses.json) · [Intervention](HOLD.md) · [Paired results](hold.json)

The natural cell in 12000095 uses states 2 and 4 after the two
nine-offer histories. One empty tick sends both to state 0. Both
then switch after the loss. Nothing about the food's reliability
changed while they waited.

In 12100096 the most common qualifying controller voluntarily
takes and declines exactly the same offers as the first. Its two
states are 6 and 3. One blank maps them to 6 and 0. The distinction
survives all five allowed gap lengths. This comparison uses each
table's original shortest witness. Both have an identical pair of
histories. The second example was chosen to illustrate the contrast.

## How many keep the distinction?

Start with the same 24 representatives as in the removal test.
Sixteen also pass the matched-order search with no delay. Seven
survive the one-tick delay test, six retain the behavior at every
delay. Of the 16, four lose the state distinction at the first
blank, four try to gather on it and one loses the required
preference. One more switches on both losses after two blanks.

Across all 282 pool and genotype records, 222 pass without delay,
179 pass after one blank and 171 pass continuously through five.
Some recover after an intermediate miss. Eleven of 24 pools have
at least one continuously successful table. Records within a
population share ancestry. Counting all genotypes weights some
families heavily. The proportion of these records passing does
not estimate prevalence among new independent populations.

## A direct intervention

Change only the next state on a refused blank from the stronger
state. Compare keeping that state with clearing it to zero. Check
all five delays again. Neither intervention changes which actions
are available. A transition can also be used in other histories.

In 4,096 new lives per controller and setting, retaining the state
raised mean net energy by 5.21 and 7.06 in the noisy setting
(paired standard errors 0.78 and 0.67). With the same low rate of
real changes and reliable meals it cost 25.88 and 24.29. With
faster changes and reliable meals it cost 24.31 and 19.58.
Removing the gaps gave identical paired outputs in every case.

Even the energy advantage under noise came with a warning.
There were 3,651 versus 3,686 survivors for the first controller
and 3,687 versus 3,697 for the second, retaining versus clearing.
Higher average income does not guarantee fewer deaths. These
selected, nonreproducing lives do not test family survival. The
[population replay](fork/README.md) tests a different transition,
the one that stabilizes successive gains.

The [resident experiment](gapfork/README.md) subsequently tested
the blank transition in two actual evolving populations. Retention
helped family persistence in both selected cases. Offspring and
continued mutation are part of that outcome.
