# Two routes to the same four-state food rule

[Roadmap D2](../../../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime) ·
[Population question](../PLAN.md) · [Decision theory](../theory/README.md) ·
[Replay plan](PLAN.md) · [Live case](LIVES.md) · [Edit order](ORDER.md)

**A substantial physical improvement was invisible to the eight-pair
test.** In one slow-changing pool, an edit that restored a founder
allele raised mean net energy by 84 in matched voluntary lives while
leaving the test score at four of eight. Another edit added about 13
and completed the exact rule. A separate branch took the same steps
in the opposite order, reached the rule first and died out. Both
branches shared a recent ancestor.

This follows a previously identified uniform draw in pool 6000001,
with four states active and a 1/16 chance the rule changes at each
blank. The case was selected for its terminal controller. It provides
a reconstructed history, with **one pool** as the unit of evolution.

## What the cells actually did

A cell keeps a preferred food sign and a prediction of whether a blank
reverses the paying sign. It gathers only on its preferred sign. A
harmful harvest changes both predictions. A blank changes the preferred
sign only when a reversal is expected. Here “exact” means matching this
policy for every allowed sequence of observations. A hidden change can
still make its prediction wrong.

The **uniform draw** 231845 was born at tick 65534. It took bad negative
food, lost 10, changed both predictions and rested through one blank.
Its resulting preference was wrong. The census closed before the cell
had a chance to act on it. Observing this genome in the final histogram
alone would tell us little about this individual's experience.

The **first exact ancestor** of that draw, 77365, used its new transition
in its third decision. At tick 27970 it gained 6 on negative food. After
one blank the same food cost it 10 at 27972. The paying sign had flipped.
The cell switched to positive and began expecting further flips. At
27982 it declined positive food on the next return. Keeping the corrected
sign but retaining the old prediction would have cost 9 more energy
on that decision. It got all 12 remaining returns right after its first
miss, produced two children and was displaced at 28044. The hidden
rule was reversing throughout this life.

For a **changing rule**, the nearest qualifying direct ancestor was
the grandparent 231084, second screened and genetically identical to
the draw. It made eight correct returns out of ten. When the rule
changed from reversing to stable at 65383, it declined good food, then
lost 10 at 65386 and corrected both predictions. At 65389 it avoided
bad food, saving 9 compared with retaining the old prediction. Its
continuing child was born at 65396. The rule changed back at 65412.
The cell missed again and was displaced at 65416 without a second
demonstrated correction. The exposure criterion includes ticks after
the continuing child was born.

## Two edits in opposite orders

The two branches split from 49044, born at 20323. In both, only two
subsequent edits through exact entry changed reachable actions. Every
intermediate genome was compared with the shared ancestor carrying
just the corresponding edits. They agreed for all legal cue and outcome
sequences with single blanks, ignoring energy limits.

- Bit 13 sends a harmful negative harvest in state 0 to state 3
  instead of 1. Both states prefer positive. State 3 predicts a flip at
  the next blank. State 1 predicts stability.
- Bit 35 keeps a successful positive harvest in state 1 instead of
  sending it to state 3. This preserves a stable prediction when a
  correct harvest provides no reason to switch.

The **first** branch changed bit 13 at 20664, then bit 35 at 21694.
Carrier 53475 used the newly changed transition nine times, missed one
of two returns and was displaced without offspring 36 ticks later.
The **surviving** branch changed bit 35 at 23579, then bit 13 at 27969.
No investigator chose either path during reproduction.

## The paired score missed intermediate gains

The four matched copies below use the shared background. Each row has
512 isolated lives and 26,360 scheduled returns under the slow rule.
Return accuracy includes missed opportunities after death. Net energy
includes every payment, even on a lethal choice.

| Changes from 49044 | Paired histories | Correct returns | Mean net energy | Deaths |
|---|---:|---:|---:|---:|
| Neither | 4/8 | 76.79% | 422.43 | 2 |
| Bit 13 | 4/8 | 77.48% | 427.02 | 2 |
| Bit 35 | 4/8 | 89.04% | 506.38 | 0 |
| Both | 8/8 | 90.97% | 519.00 | 0 |

The surviving branch's final edit added **12.62 energy** on average
(95% paired interval 11.16 to 14.07) and 1.93 percentage points of
return accuracy (1.74 to 2.11). Reverting it in the final draw gave
the same comparison. On a fixed rule the difference was 3.74
(2.96 to 4.51), on independent changes 2.10 (−2.34 to 6.55).
The slow-minus-independent difference was 10.52 (5.81 to 15.33).
The first branch's last edit added 91.98 (88.44 to 95.64) under the
slow rule. Together the two edits gained 8.03 more than the sum of
their individual gains (6.72 to 9.34). This interaction was examined
after identifying the two successful routes.

Under slow changes, the strongest of the fixed hold and flip rivals
reached 53.35% and 271.56 energy. The simple adaptive switch with the
same initial guesses tied the evolved controller decision for decision.
Other starting guesses reached up to 91.05%. No extra hardware cost is
modeled. The assay does not demonstrate superiority over a simple adaptive
competitor or broad learning.

## Earlier steps and later losses

There were 699 parent-child links from founder 15 to the terminal draw.
Of 82 single-bit edits on that path, 19 changed a reachable action.
The last 37 edits after exact entry left all actions unchanged. In
29 cases an edit restored a founder allele, in two an edit returned to
an earlier complete word. These categories overlap.

Three consecutive behavior-changing edits before the final one were
reversions. Bit 14 reverted at 19354 and first brought the paired
score to four. Bit 57 reverted at 20126. Bit 35 initially changed
at tick 130, generation 2, when it could not affect an action. It
became behaviorally relevant after a different edit at 4091, briefly
lost that property from 13049 to 13115, then reverted at 23579.
The score stayed at four for 92 direct ancestors. Earlier changes
also decreased physical utility in some cases. Following a surviving
line does not establish a sequence of individually selected improvements.

In the whole pool, 45,162 individuals matched the full switch, including
392 with no observed turn. Same-tick displacements and births at the
terminal cutoff both count. A full branch starts when a full child has
a non-full parent. There were 322 such entries. In 103
the switch was new on that path, in 219 it had been lost earlier.
Of the latter, 113 restored the nearest full ancestor's entire genome.
There were 8,803 non-full children of full parents. An exit describes
inheritance by a child, leaving its parent unchanged. Full residents
disappeared nine times before becoming continuously present from tick
26186.

All residents already descended from founder 15 by tick 7248. By
46340 all descended from 77365 through ancestor 129130. At termination
93 of 256 were full switches, including 63 uninterrupted from 77365
and 30 from two branches that reacquired the switch. Another 18
passed only the exact fixed-rule test. Neither earlier census draw
was a direct ancestor of the final draw. Repeated entries, shared
founders and many table variants here provide no independent replications.

## When did an update have evidence?

For each harmful harvest in the 458 full-switch direct ancestors, make
one fork that keeps the new sign but restores the prior mode prediction.
On identical inputs the two copies must make identical choices until
the next return and opposite choices there. Measure the immediate
difference on that return only. Retain the cases that end before it.

There were 935 updates, 908 with a return before removal or cutoff.
The actual decision was correct 764 times and wrong 144. Descriptively,
the following breakdown separates the amount of information available
at the loss.

- After precisely one blank since an earlier harvest, the two observed
  meal outcomes identify whether the paying sign just flipped. The next
  return was correct 569 of 610 times. Another 24 queries were cut short.
- A first meal identifies the current sign but cannot identify a rule.
  The next return was correct 122 of 213 times.
- After multiple intervening blanks the result was 73 of 85, with
  three more cut short.

Restricting each life to the tick that produced the continuing child
or earlier gives 397/423, 121/212 and 42/51 respectively. These
survival-conditioned histories cannot estimate a population-wide
learning rate. The alternative action's energy is a local comparison.
Summing it cannot establish a change in lifetime reproduction or
survival.

## Reproduction and evidence

From the repository root with Python 3.10+ and a C++17 g++ compiler,
run the following. The second command replays and checks every output
byte. Its optional `--write` replaces this folder's six evidence files.
All temporary histories stay outside the checkout. This is a serial CPU
replay of a CPU archive.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.lineage
python3 -BS -m unittest "$m.test_lineage"
python3 -BS -m "$m.run"
```

[Independent replay](replay.cpp) reproduces the three complete ledger
lines byte for byte, including histograms, uniform ranks and cumulative
counters, both with and without tracing. The original ledger does not
contain a pedigree. The IDs and individual traces are deterministic
reconstructions, additionally checked against census counts, action
totals and individual transitions. Both behavioral observers cross-check
the structural classification of all 39,476 observed genomes.

- [Results](results.json) includes source and evidence digests, draws,
  branch counts, live observations and effect estimates. Intervals are
  pointwise percentile intervals with 4,096 resamples of the 128 entire
  tapes, keeping four starting conditions together and the same indices
  in every arm. Each triple gives the estimate, lower and upper limits.
  Rates 0, 1 and 8 are out of 16. Sampling uncertainty concerns only
  those synthetic schedules. There is no correction across comparisons.
- [Path](path.tsv) includes clonal births. A witness is a shortest
  common history leading to different actions. A and B denote good
  negative and positive meals, a and b harmful meals, − and + indicate
  rests, a dot is a blank, and ? marks the query. A blank witness
  field on an edit means no action ever differs. The final two fields
  test the indicated hypothetical toggles at each background.
- [Entries](entries.tsv) lists contiguous class branches. Threshold 1
  includes both exact classes, threshold 2 the full switch only. Their
  counts overlap. Previous is the nearest prior qualifying ancestor or
  zero. End is exclusive for post-tick occupancy. Status X denotes
  displacement, D death and L still living at the final cutoff.
- [Observed decisions](ticks.tsv) contains every tick of the four cases.
  Sign and mode are hidden truth. Pref and predicts_flip describe
  the pre-action state. Edit_used records execution of a newly altered
  edge. From_tick identifies the loss that initiated an alternative.
  Delta is actual minus alternative immediate energy.
- [Ancestor exposure](exposure.tsv) retains all 458 ancestors and both
  time windows. To_birth is a subset of life. The two rows for one
  actor must never be added together.
- [Matched schedules](utility.tsv) gives every distinct path genome and
  additional counterfactual or comparison genomes. For each of 95
  words and three rates, a separate Python evaluator verifies the
  first complete tape against the C++ evaluator. All schedules retain
  failures. Rival names use the starting sign bit, and for adaptive
  rivals the next bit also specifies the starting reversal guess.
