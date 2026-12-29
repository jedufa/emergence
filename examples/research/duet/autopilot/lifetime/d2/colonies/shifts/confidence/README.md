# How much should one bad meal count?

29 December 2026 · [Roadmap](../../../../../../../../../ROADMAP.md#start-here) · [Reproduce](REPRODUCE.md) · [Original plan](PLAN.md) · [Revised ecology](richer/PLAN.md)

One evolved cell switched foods after one success and one loss.
After two through six successes it would give the same food another
chance. A second loss made it switch. Changing the order of previous
meals could flip the decision even when age, energy, recent reward,
offers and actions all matched.

Here **confidence** means that accumulated experience changes how
strongly a new setback changes a choice. The cells were never given
a confidence variable, a probability, the true rule, an instruction
to count or a reward for passing these tests. This is a narrow
behavioral result in digital organisms. It says nothing about a
subjective experience of certainty.

[The timing follow-up](timing/README.md) asks whether natural selection
changes how much weight to give those successes depending on when
they can go stale. It also checks two mutations at their original births.

## Two points in one life

[All 661 choices](richer/life-12000095.csv) · [Line of descent](richer/ancestry-12000095.json) · [Reversion](richer/stability.json)

Cell 596708 in pool 12000095 produced seven offspring. Call the
negative cue A and the positive cue B. At tick 261282, after one
good A, it lost ten on A and switched. At 261283 it declined A.
That meal would have paid, so switching cost ten relative to staying.
At 261512 a bad A followed four good ones. It kept preferring A
and refused B at 261513. Changing back one inherited bit makes it
take B and lose ten instead of one. Waiting saved nine here.
The cell could get a particular decision wrong and still respond
to useful information.

These natural episodes differ in more than experience. The following
controlled comparison separates the causes. Take two copies of that
same table at birth. Offer three A, four B, then two A. Both decline
every B voluntarily. The five A meals pay in these orders.

- First copy gains, gains, loses, gains, gains.
- Second copy gains, gains, gains, loses, gains.

Both reach age nine with 86 energy, both just gained nine and both
prefer A. Give both the same loss on A. The first still prefers A.
The second prefers B. A reward keeps both with A. A second loss
switches the first. Choice probes use separate unadvanced copies.
The second copy would refuse a further A. No meal is forced.

An observer who knows the environment calculates a 67.6% versus 44.4%
chance that A would pay if offered at the next signed opportunity.
That crosses the immediate energy threshold of 9/19, since a gain
pays nine, a harmful meal costs ten and resting costs one. After the
second loss the first probability is 34.8%. These are predictions
from the observation history, never inputs to the cell. The example
was found by a [bounded search](richer/ORDER.md). Agreement on chosen
histories is weaker evidence than calibration over all histories.

## How the response arose

One edit at birth 594928 changed where a successful A in memory
state 2 led. Before, three consecutive successes cycled from 0 to 4
to 2 and back to 0. Afterwards the third success stayed at 2.
Repeated gains could now maintain the stronger response. The later
cell has one more edit, on an impossible rise during an empty tick.
Reversing the earlier bit on the weak controlled history changes the
ninth choice itself. We did not force that altered copy through the
remaining meal.

The [stabilizing edit](richer/STABILITY.md) increased mean net energy
by 5.39 on 4,096 new noisy lives. It cost 8.48 on reliable slow lives
and 9.93 on reliable fast ones. The ancestor's actual family reached
19 and ended with five members. We selected it through an endpoint
survivor, so the original outcome alone would be circular evidence.

In a [second experiment](richer/fork/README.md), copy all 256 slots
immediately after the ancestor was born. Undo only its bit in one
copy and allow mutation and reproduction to continue. Across
4,096 new paired futures, 301 intact families and 238 reverted
families still had a member 1,791 ticks later. The gain was **1.54
percentage points** (209 intact only, 146 reverted only, exact
paired p = 0.000973). This concerns one birth in one community.
Descendants can lose the bit. It measures family persistence.

One empty tick erased the difference between the two pre-loss
memories of the observed cell. A second evolved controller faced
the same histories and kept the distinction through five empty
ticks. [Changing just the update on a blank](richer/RETENTION.md)
raised mean energy under noise when memory was retained, yet
slightly fewer individuals survived. This is a separate edit.

We then [changed that same blank transition in living populations](richer/gapfork/README.md).
For each table, choose the first resident with that exact table at
the endpoint. In 2,048 paired futures per resident, retention raised
the chance of having family left after 1,791 ticks from 312 to 367
cases in 12000095 and from 127 to 166 in 12100096. Both paired
tests passed the registered .025 cutoff (p = .0113 and .0122).
The natural first controller resets. The natural second controller
retains. Both started in the stronger state, with 126 and 63
energy respectively. Each pair is conditional on one observed
resident, and the difference between residents is uncontrolled.
Death of a founder is compatible with a flourishing family.

## How often it appeared

[Selection protocol](PLAN.md) · [Repeat](repeat/PLAN.md) · [Prices](richer/prices.json) · [Secondary comparisons](richer/VALIDATE.md)

Two sets of 512 assigned populations began with the same warmup
rules. Each pool had 256 slots. Newborns inherited a table with
a chance of mutation, and began with private state zero. The
table chose whether to gather using the offer and its current
state. It could update the state using the cue and whether energy
rose. Reproduction at 128 transferred 64. No teacher, imitation or
training score entered population selection.

After 65,536 warmup ticks we copied each pool into different
conditions. A food opportunity may be followed by one to five
empty ticks. In the exposed arm the underlying rule changed on
average once in 32 food offers and one payment in eight was inverted.
The fast reliable comparison changed the rule with probability
121/512 on each offer. It matched the noisy world's expected
frequency of disagreement between adjacent apparent paying signs.
This matches the offered sequence, not necessarily what a selective
eater experiences. A third arm kept the same slow rate of real
changes and removed errors.

At the original gain of six the first two arms had **no population
left** at their first checkpoint in either set. Of 1,024 assignments,
904 were occupied at the split. The last challenged branch died by
tick 7,068. In the slow reliable arm 873 remained at tick 524288.
[One surviving table](diagnosis.json) passed a fixed order test with
pauses but switched on a loss after every uninterrupted streak
from one to nine gains. Order sensitivity alone does not establish
strengthening with experience.

We kept this negative result. [A stationary calculation](richer/PLAN.md)
led to a new gain of nine, the smallest integer giving an immediate
switcher more than 0.25 surplus per food offer in both challenged
settings. We reused the same starts and shortened the follow-up to
262,144 ticks. All revised arms use that price and horizon. No
successful controller was planted in these populations.

### What the original tests found

[First set](richer/results.json) · [Second set](richer/repeat/results.json)

One uniform draw per occupied endpoint preserved natural abundance.
An empty population scored zero. The first fixed order comparison
found five positives against zero in the first set, p = 0.0625.
It found twelve against zero in the repeat, p = 0.000488.
**The original requirement to pass twice failed.** The observer
still favors the same food in both of those fixed histories.
A second fixed pair that crosses the predictive boundary had
zero positive draws in both challenged arms in both sets.

On new noisy lives net income favored the exposed draws in 196
pairs against 58 with 258 ties. The repeat gave 191 against 74
with 247 ties. Even among jointly occupied pairs the summed
advantages stayed positive at 74,006 and 43,423 energy. Extinction
and missing opportunities contribute to the all-assignment scores.
The income comparison establishes adaptation to this setting,
without isolating the reason.

### More specific tests

[First set](richer/confirm.json) · [Repeat](richer/repeat/confirm.json) · [Slow control](richer/reliable/results.json) · [Slow repeat](richer/reliable/repeat/results.json)

For the full response, require a switch after one gain and a
loss, tolerance of one loss after **each** of two through six gains,
a switch on another loss and retention after reward. Require the
same result when the shorter histories are padded at the beginning
with voluntarily declined blanks. Test copies use a common energy
for this mechanistic probe. The matched-order test instead pays
the full physical cost of the history and holds energy equal.

- **Whole populations.** At least one final cell passed the full
  response in 12 of 512 noisy populations in each set, against
  zero fast reliable in each. The two-sided paired sign p was
  0.000488 in each. The slow reliable control gave one and zero.
  Endpoint occupancy was 864 noisy, 828 fast and 901 slow.
- **Uniform draws.** Only one noisy draw in the first set and four
  in the repeat passed the full response. The broader matched-order
  search found 20 against one fast reliable in the first set and
  26 against five in the repeat. Slow reliable gave seven in each.
- **Same controller.** At least one controller combined both
  properties in nine and eleven noisy populations. Only three
  uniform draws combined them, all in the repeat.

The secondary population and matched-order comparisons were frozen
for the repeat after seeing the first set. The full response is
specific to at least one sign. It need not work symmetrically.
Populations, draws and related individuals are different units of
evidence. The assigned identifiers are disjoint here. No complete
historical inventory certifies them as globally unused.

## Beyond a capability test

[Opportunity rules](richer/LIVES.md) · [First events](richer/signed.csv) · [Repeat events](richer/repeat/signed.csv) · [Balanced analysis](richer/balance.json)

We followed 3,456 births carrying the selected exact genomes.
In 70 lives from nine pools we saw both responses in the same
individual on the same food. One pool contributed 39 lives.
Among qualifying losses with an immediate signed next tick,
the original food would have paid in 276 of 573 cases after
one gain and 165 of 238 after more. Swapping the two private
responses on copies cost 1,072 energy in aggregate on those
811 single decisions. This is a one-decision intervention.

Giving each of the nine pools equal weight among dual-response
lives left a 17.5 percentage point gap in payment probability.
Five of nine had a positive gap. With those weights the response
beat always switching by 2.22 energy but trailed always waiting
by 0.55 on these events. This restricted sample cannot stand in
for lifetime performance.

[Removing the extra tolerance](richer/benefit.json) in the most
abundant qualifying table from each positive pool reduced net
energy in 11 of 12, then [12 of 12](richer/repeat/benefit.json),
on 1,024 new noisy lives per controller. It helped in 24 of 24
slow reliable and 23 of 24 fast reliable cases. These are selected
tables. An edit can affect other histories too.

A second example, [pool 12000009](richer/PARENT.md), shows why
the ancestor matters. Disabling the second-gain transition hurt
the child on noisy lives. Yet its real parent reached resistance
after just one success and did better. The child never had the
critical loss in its 76 observed decisions. See [balanced contests](richer/arena/README.md)
and [rare establishment](richer/window/README.md).

### Limits and next decision

In the [two-reversal test](richer/twice.json), 23 of 24 selected
controllers beat unrelated feedback by at least ten percentage
points, but none cleared the same margin over the strongest
simple policy. The best scored 80.45% against 80.99%. The pooled
score was 71.9% versus 30.1% with unrelated feedback. Death
removes future chances and all 192 scheduled offers count in
each of 512 lives per controller. This does not establish
improvement separately after each reversal or broad learning.

[Four active rows](richer/four/README.md) can implement the full
response. The [native ERG study](native/README.md) measures a
different, spatial engine. Its aggregate exports cannot establish
the individual mechanism. [Historical GPU cohorts](../../../../../../experience/erg_memory/d2/resolve/README.md)
were exploratory as well.

The strongest next question is whether a lineage evolves to
keep evidence through irrelevant pauses yet change its mind after
genuinely contradictory meals. Freeze survival and reproduction
alongside energy. Require a second selected birth in another pool
before generalizing the family effect. Keep controls for reliable
feedback and simple counters, and retain every failed assignment.
