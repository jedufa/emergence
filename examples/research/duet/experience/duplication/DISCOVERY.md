# What limits the evolution of memory in Duet?

**CPU research · 28 December 2026 · W32 · No production changes**

The strongest result was a change in what agents could observe about
their own past. With energy alone, **one of 192** fresh populations
survived. With an additional reading giving just the sign of their own
harvest, **37 of 192** survived. They still had to discover how to use
it. When the habitat required a longer delay, far fewer populations
connected an old observation to a useful action.

My recommendation is to **keep the six-row ceiling for the next
comparison**. Test how readily a mutation can connect an existing
observation to a later decision, with an explicit price for storing it.
Keep early reproductive failure as a separate experiment. No production
sensor, mating rule or brain change follows from these trials.

## One agent shows what actually evolved

Agent 142840, born in a three-phase world, received its own harvest
after each tick. Its first row registered the harvest. A second row
negated that value one step later. A third copied the second row on
the following step. No period or target delay was supplied.

At decision 50,415, the last two harvests were both zero. The third
was +1. That memory **lowered the vote for resting by 576**. Gather
won by 397 points over rest. Replacing just the +1 with zero made
rest win by 179. Both CPU builds agreed and a separate Python replay
reconstructed all seven motor scores from the captured native scores
and two inherited strands. [Trace the calculation](outcomes/period/paths/witness/README.md).

It would be easy to mistake that clean example for the only successful
strategy. We perturbed all votes that isolated the third harvest, then
the complementary set of votes, then both. Respectively **six, four
and zero** of the six three-phase survivors remained alive. Four
populations survived either intervention separately, including the
one containing this agent. [Inspect the six paired cases](outcomes/period/votes/README.md).
The interventions isolate direct votes. Indirect contributions through
other rows remain possible.

## Which changes made survival more likely?

A founder key specifies one world starting with 256 random policies
and no added memory. Matched comparisons use the same starting keys.
Memory fees are pooled during 57,600 developmental ticks. The next
14,400 ticks charge individuals and increase food risk from 144 to
384 in 1,024. Mutation stops while reproduction continues. Each cell
below counts worlds with at least one survivor at 72,000. Every assigned
early extinction is included.

| Observation or mechanism | First 256 keys | Fresh 192 keys |
| --- | ---: | ---: |
| Energy alone, physical copy | 2 | 1 |
| Active self-connections allowed | 1 | — |
| Live template with split motor weights | 10 | — |
| Extra action effort | 15 | — |
| Unsigned harvest amount | 4 | — |
| Harvest signs shuffled among agents | 2 | — |
| Personal signed harvest | **57** | **36** |
| Sign of personal harvest | — | **37** |
| Net energy change | — | 28 |
| Sign of net energy change | — | 27 |
| Start and end energy readings | — | 12 |
| Duplicate end reading | — | 3 |

* **Meaning matters.** Signed harvest had 55 gains and no losses
  against energy in the first comparison and 35 gains and no losses
  on the fresh keys. The first comparison preserved harvest amounts
  while shuffling signs, weakening the association with the agent's
  own outcome. Both signed-intake advantages and all four comparisons
  of supplied outcomes against energy on fresh keys survive an
  additional correction across 32 tests. The sign of harvest has
  three values, negative, zero and positive. The experiment does not
  establish that discarding magnitude improves survival.
* **Information and ease of use differ.** Given the ending balance,
  the starting balance and net change can be derived from one another.
  Net change also reflects fees, movement and reproduction. Supplying
  the change produced 28 survivors versus 12 for the raw pair. That
  difference passes the six-test correction but misses the wider one.
  The raw pair versus duplicate comparison misses both. Among the
  twelve raw-pair survivors, five could survive keeping the true
  starting reading only on opposing input signs, six only needed it
  on start-only rows, and one needed both classes.
* **More memory can change behavior without improving survival.**
  A self-connection let a one-row agent act on a seventh reading
  even when the most recent six were fixed. There were 44,699 changed
  choices, yet just one survivor. The template with split outputs
  also produced more survivors than copying in this sample, but its
  adjusted p-value was 0.231. Only 1,247 of 30,720 agents in the
  original copy cohort were at the six-row ceiling at the switch.
  That observation alone cannot establish the optimal width.

[All counts](population.csv) · [Paired tests](paired.csv) ·
[Duplication](relative/README.md) · [Self-connections](recurrence/README.md) ·
[Sensor controls](feedback/README.md) · [Fresh comparison](outcomes/README.md) ·
[Raw readings](readings/README.md) · [Subset tests](readings/routes/README.md)

## Where a longer delay breaks down

We used the same 96 starting keys under each schedule. A site has
several alternating food streams. Three ticks ago refers to the current
stream in a three-phase world, provided the agent stayed at that site.
Here the schedule was present from birth. The observations were energy
and signed harvest in all cases. Width, prices and mutation rules were
unchanged.

| Phases | Entered challenge | Survived | Enough rows at entry | Had a path at that delay | Late choices changed by replacing that reading |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 22/96 | 20/96 | 88.25% | 78.74% | 10.00% |
| 3 | 28/96 | 6/96 | 47.31% | 23.91% | 2.37% |
| 4 | 27/96 | 1/96 | 22.04% | 6.24% | 0.029% |

The middle percentages count agents at the switch. The last column
counts sampled developmental decisions. Every entrant had at least
some agents with enough rows. Only 11 of the 27 four-phase entrants
had any path from a fourth harvest to a motor preference. Mixed
calculations can still work. In the four-phase survivor, the example
row used the negative sum of all four recent harvests.

All six original three-phase survivors survived each of three new
food fields. Replacing the third reading reduced 18 successes to
zero. Replacing the second or fourth preserved all 18. Those fields
reuse the same six developmental histories. The original intact
versus third-replacement contrast has adjusted p = 0.156 across its
five planned tests. The selected cases show a mechanism. They leave
its population frequency uncertain. The four-phase survivor survived
only one of three additional fields. Changing period also changes
the realized hazard sequence and duration of each block in ticks.

[Development from birth and new fields](outcomes/period/README.md) ·
[Connection and action census](outcomes/period/paths/README.md) ·
[Earlier manually shifted readings](feedback/timing/README.md)

## What happened to the original 365 entries?

All 365 marks in one earlier population came from **two writing births**.
Of them, 308 were copies of a link created at tick 39,025 and 57 were
copies of a sensor created at 41,941. The link was silent initially.
Its first change to a winning action came 4,378 ticks later, when the
vote was effectively constant. Another branch later distinguished
different past outcomes. Removing the 308 links at the switch led to
extinction on all five fields. Removing only the 57 sensor marks
preserved survival on all five.

Other agents naturally expressed a simpler calculation, the difference
between the second and third energy readings. In 27 of 35 carriers it
changed real choices. Across 5,745 mature choices it changed 493 winners.
The 487 gather/rest switches added 2,206 units of immediate energy in
the private comparison. By challenge step 856 the remaining strands
could no longer recreate the formula under the frozen inheritance rule.
An immediate benefit did not guarantee persistence.

Clearing two sites together across the population rescued five of five
fields where clearing either alone caused extinction. Introducing the
double change in just one agent at a time left no tracked copy at the
horizon in 100 owner-field contexts. Even the unedited control retained
a label in only three. Broad rescue and spread from rarity ask different
questions.

[Ancestry](lineage/README.md) · [First decisions](lineage/assembly/README.md) ·
[Compensating edits](lineage/function/README.md) ·
[Routes through inheritance](lineage/routes/README.md) ·
[Natural carriers](lineage/natural/README.md) ·
[Information already present](lineage/phase/README.md)

## A separate early failure

In the first 256 keys, 181 worlds died by tick 2,400 before any nonzero
copied input. Of those, 179 had produced offspring. In 126, separation
of otherwise funded mates was the most frequent barrier after the last
birth. This repeated in 97 of 142 early losses in the second cohort.
It is a description of dying populations, not a causal test of distance.

Lowering the parental balance threshold from 60 to 54 for the first
512 ticks improved survival through tick 4,800 from 60 to 89 of 256.
The new comparison went from 40 to 53 of 192 but missed the replication
threshold (p = 0.079). Keep the original mating rule while studying
memory. [Opening study](establishment/README.md) ·
[Replication](establishment/replication/README.md)

## Follow-up to the original proposal

The [priced delay experiment](delay/README.md) is now complete. The
proposal below records the prediction before those runs. Survival
improved against paid sham with signed harvest. The separate fresh
energy-only test failed to repeat a promising pilot example.

### Original prediction

Test a general mutation that changes the delay of an existing
connection by one step, with no reference to food, habitat period or
desired action. Allow the same mutation on both sensory and internal
links. Compare ordinary inheritance, a neutral control with the same
mutation opportunities and storage cost, and mutable delays. Require
each extra stored value to pay the same stated cost across comparable
arms. Repeat with energy alone and signed harvest, using fresh keys
and separately assigned food fields. Keep the existing six rows and
the usual reproduction rule.

The prediction is that easier access to older values will increase
both the frequency of effective paths and survival in three- and
four-phase environments. More paths without improved survival would
point next to how votes combine, what storage costs, or which strategies
survive inheritance. Preserve early losses, count all founders and
freeze the tests before assigning keys. This is a proposal only.

## Scope and reproducibility

These are isolated serial CPU research builds. The five main panels
contain **3,648 histories on 448 unique keys and 60,880,792 ticks**
including their private challenges. The new three- and four-phase
panels add 192 histories and 3,803,632 ticks on reused keys, giving
**3,840 histories and 64,684,424 ticks** in this accounting. These
totals exclude the selected ancestry work, short establishment tests,
extra diagnostic replays and build repeats. The per-study controls
distinguish full replays from alternate-build subsets. The 32-test
adjustment applies to the five main panels only.

All added observation channels and self-connections had no added
receptor or wiring price. This makes them useful diagnostic changes.
Survival here measures persistence through a specific challenge.
There is no general test of intelligence or open-ended evolution.

Run the offline audit from the repository root. Each study links its
simulation recipe and retained public evidence. The audit checks
records, calculations and reproducible identities without rerunning
the simulations or requiring GPU hardware.

```bash
python3 -BS examples/research/duet/experience/verify_inheritance_studies.py --section memory
```
