# Lifetime Investigator for food feedback

From the repository root, use a fresh directory outside the checkout.

```sh
WORK="$(mktemp -d)"
python3 -BS -m tools.eiel assist investigate lifetime --history --stock 8 --out "$WORK/history"
python3 -BS -m tools.eiel assist investigate lifetime --controls --out "$WORK/controls"
nice -n 19 python3 -BS -m tools.eiel assist investigate lifetime --demo --jobs 1 --out "$WORK/live"
python3 -BS examples/research/duet/autopilot/lab.py investigate lifetime --audit "$WORK/live"
```

Only `--demo` builds the CPU probe, using g++ and a private copy of the W32
sources. The default uses the first sampled historical UID in file order.
`--case SEED` selects a registered origin before outcomes, including losses.
No campaign, birth selection, population endpoint, model or network is involved.

Read `review/Review.md` or open `review/Investigator.html` offline. The
existing desk accepts `review/book.json`. Its proposal cannot schedule work.
`evidence.json` binds source inputs and the native transcript when applicable.
`verdict.json` contains per-copy ledgers. The offline audit reconstructs
both the verdict and the review files from the same checkout. Use
`--expect SHA256` with the original receipt_sha256 for independent pinning.
Checksums alone do not authenticate the producer.

## Interpretation

The archive recounts a separate stock experiment. A completion can include
a fatal last action. A complete copy that never gathered had no gathering
feedback. Other copies require their own exposure checks.

The constructed histories test conditional expression only. The living test
samples at tick 57596 and enters at 57600. Two dependent polarities reverse
the middle payoff twice. Low remains harmful and high beneficial. Scrambled
copies share the same balanced middle payoffs across polarities. The sham
repeats the copy operations. Phase-boundary resets test carry-over only.
Each 16-choice window keeps its scheduled denominator after deaths.
Exposure requires a surviving middle harvest and a later live middle offer.
The screen requires six of eight correct middle choices and three of four
at each anchor. Scores use the switched target across arms. A separate
counter records agreement with each arm's own payoffs.

At the end of each window, detached low and high choices start from the
same state as the middle probe. A four-choice continuation compares net
energy under common offers. Current physiology can still differ between
branches. The reader reports those mismatches, missing probes and ties.
Support also requires matched, anchored opposite responses, gains over
scrambled and fixed policies and the damage and survival checks in
`scoring.py`. The external timing rule is a window calibration only.
A single schedule cannot demonstrate evolved learning. General profitability
remains an alternative to an association with scent.

The default development case gave three exposed change windows out of four.
Both supplied policies died on the final scheduled decision and missed
their last probes. The fixed inherited readout at gain 96 also has a
32-point scent contrast width, insufficient to switch the middle at
identical current inputs while retaining the anchors. This exclusion is
specific to that policy and surviving positive-energy updates.

---

# Can an individual move its gathering threshold?

28 December 2026 · [Roadmap](../../../../../../ROADMAP.md#start-here) ·
[D2](../../../../../../ROADMAP.md#d2-learning-within-one-lifetime) ·
[Prior living study](../living/README.md)

## Interpretation

The original ascending three-cue task **cannot** distinguish learning
among these 126 archived controllers. Their scores cannot move between
the two required thresholds by private feedback alone. A six-row
designed controller can do that in the existing engine using a short
difference in energy. It missed the planned margin over a two-step
rule. One selected donor circuit changed a single living decision after
two harvested meals in opposite orders at identical final energy.
That leaves the full threshold and any benefit from learning unproved.

These are CPU reference checks. They use archived states or isolated
native decisions and add zero evolutionary histories. The scientific
units in the archive remain the original assignments. Additional stocks,
histories, schedules, builds and interventions are paired diagnostics.

## Archived observations and bounds

The [entry plan](PLAN.md) kept all 512 assignments, with 384 early
losses, 2 losses at entry and 126 available at tick 57,600. Hold all
current inputs fixed except scent. At −16, 0 and +16 require one
history yielding rest, rest, gather (005) and another yielding rest,
gather, gather (055) at the same stock. A single history supplies the
private state to all three sensory forks. All seven actions compete.
The first maximum wins. The [table](contexts.csv) uses the factual
private state for its factual column, with the three forked scents.

| Private histories allowed | Middle alone at stock 32 | Both patterns at stock 32 |
|---|---:|---:|
| Independent signs on receptor-driven rows | 10 | 0 |
| Fixed prefix, last balance fixed, ten intervening balances bounded | 5 | 0 |
| One earlier reading of 16 versus 128 | 1 | 0 |
| One earlier reading minus versus plus one, floor of one | 0 | 0 |

All four counts for both outcomes at abundant stock were zero. The
first two rows are upper bounds. The single wide case, UID 169945,
changed the middle at five lags. The last two rows hold all later
balances unchanged and imply no physical reachability. [Entry results](entries.json)
include hashes for 56,826 private updates checked in both native builds.

### Why the original task fails

This argument was developed **after** the entry study. At matched
current inputs the gather score minus the rest score is B + m x,
where x is scent and m the difference of the two scent coefficients.
For 005 and 055 we need m positive and two B values in (−16m, 0]
and (0, 16m] respectively. Their distance is strictly less than 32m.
A tie goes to rest before gather. Other actions can only block either
winner. The private contribution to B moves in integer multiples of
96 times the greatest common divisor of the gather-minus-rest motor
coefficients on driven rows. A zero divisor means it cannot move.

[The certificate](span.json) excludes 95 for slope, 23 for lack of
private contrast and 8 for coarse steps. Even m = 3 would require a
step below 96. The sole higher slope, UID 175514 with m = 4, has step
480. This exclusion holds at **any fixed values of the other inputs**
for these controllers and gain. Changes in those inputs could still
affect choices.

[The wider plan](RANGE_PLAN.md) tested the unsigned scent sensor's
numeric feature range −16 to +127. Spans 32, 48, 64, 96, 128 and
143 admitted 0, 0, 2, 2, 7 and 7 controllers on arithmetic alone.
At the widest anchors with any shared middle, two entries passed
under independent signs at stock 32. Neither passed the fixed-prefix
bound. No abundant entry passed. A further [interior anchor
search](interior.json) gave the same counts.

[Exploratory results](orientation.json) allow either direction and
stocks 8, 16, 32, 64 or abundant. Counts by stage in the same order as
the table were 11, 4, 2 and 0 UIDs. The two wide substitutions both
worked at stock 32 at lags 2, 4, 6, 8 and 10. UIDs 169945 and 168815
used descending triples (127, 57, −16) and (127, 96, −16). A separate
scan of [recorded first differences](../living/data/reset.csv) found
seven contexts from three UIDs with a pair of thresholds at hypothetical
cues. The prior intervention reset private state. These are score forks
on recorded histories, with no evidence of earning those cue responses.

## Opposite harvest orders

In the [isolated scorer](ORDER_PLAN.md), 123 of 126 exposed UIDs had
common first and second offers where both orders could win gather.
All remained numerically solvent. Two UIDs could change a single
rest/gather decision at identical terminal energy under both second
upkeep assumptions. None could meet the two-threshold requirement
in either direction. The [receipt](order.json) includes the common
offers and hashes for 1,512 private updates checked in both builds.

| Donor | Start | Good first / bad first | Final with second fee 0 / 1 |
|---|---:|---:|---:|
| 167386 | 47 | 52 / 40 | 45 / 44 |
| 170009 | 72 | 78 / 64 | 70 / 69 |

These calculations update age, clock and energy while reusing other
archived inputs, with hypothetical food, no movement and no hazard
damage. A common offer in this calculation does not establish a living
encounter.

### Selected donor circuits on a different body

The [transplant plan](TRANSPLANT.md) retained both selected circuits,
including their original private state, policy and starting energy.
The fixture has its own UID 1, age zero, site zero, initial health 96,
uptake 7, hazards and bills. Two native builds agreed on the [full
decision rows](transfer.json). Both offered abundant stock at −16 twice.
UID 170009's circuit moved after a good first meal, missing the second
harvest. Its two paths are unexposed to the intended pair. The initial
audit assumed a stationary body. The corrected audit follows each
recorded destination and checks movement charges.

UID 167386's circuit took both meals in both orders. Good then bad
gave 47 → 53 → 45 and bad then good gave 47 → 39 → 45. Health was 93
in both copies. Among 144 numerical scent values the next decision
switched between rest and gather at 73, 52, 10, 0 and 0 values for
stocks 8, 16, 32, 64 and abundant. No full triple worked. The
planned physical check used the first witness, stock 8 and scent 55.

| Order | Intact | Sham | Swap private states | Silence private output |
|---|---|---|---|---|
| Good then bad | Rest | Rest | Gather | Rest |
| Bad then good | Gather | Gather | Rest | Rest |

All 16 physical features agree at the query. Rest tied a movement at
695 on the first intact path and at 503 on both silenced paths. The
first-maximum rule matters. Gather won outright with 463 on the second
intact path. This intervention isolates a dependence on meal history.
The donor was selected, the body constructed and the test cue searched.

A [post hoc check](strict.json) required unique winners in both
intact histories. This retained 72 of 73 switches at stock 8, 51 of
52 at stock 16 and 9 of 10 at stock 32. The first strict pair in stock
and cue order was stock 8, scent 56. Both native builds reproduced
the entire intervention table there. The margins over the next action
were 4 for rest, 150 for gather and 4 for both silenced choices.
Meal order can change this decision even without tie breaking. These
132 of 135 switches are numerical probes of the same selected circuit.

## A designed controller in a living feedback loop

The [calibration plan](LIVE_PLAN.md) fixes all weights. Five rows retain
recent balances. A sixth takes the new balance minus the one five updates
earlier, with zero padding. The gather score is 32 + 10 × scent + 96 ×
sign of that difference. Rest scores zero and each other action −32.
Thus both anchors are fixed. At the middle, a negative difference causes
rest. Only a gather yields signed intake. Only a survivor integrates a
new balance. Upkeep still applies during rest.

[Development](development_results.json) used IDs 0–3. The same circuit
then faced [IDs 100–199](evaluation_results.json) with two unsignalled
changes, opposite starting polarities and randomized offer order. The
body, bills and hazards were shared. Stock 32 and abundant gave identical
responses because the readout ignores stock. Each build recorded 147,072
of 150,552 scheduled decisions **per stock** across the nine arms.
Each column below counts correct decisions among 3,200 scheduled middle
offers, 16 per copy. Unreached offers count as misses. Net energy sums
all 200 copies over the entire episode per stock.

| Rule or control | Change 1 | Change 2 | Net energy | Deaths |
|---|---:|---:|---:|---:|
| Five-step | 2,538 | 2,491 | +31,940 | 0 |
| Always gather middle | 624 | 1,600 | +3,362 | 61 |
| Always rest middle | 1,600 | 1,600 | +15,928 | 0 |
| One-step | 2,184 | 2,182 | +21,612 | 0 |
| Two-step | 2,417 | 2,400 | +28,218 | 0 |
| Irrelevant quality | 1,600 | 1,600 | +3,436 | 0 |
| Unchanged mapping | 2,779 | 2,769 | +35,528 | 0 |
| Clear rows at changes | 2,520 | 2,518 | +31,448 | 0 |
| Copy rows unchanged | 2,538 | 2,491 | +31,940 | 0 |

The fixed gather arm missed 976 offers per window. Irrelevant quality
gives balanced, different food while scoring the intended switches.
The unchanged arm scores its own mapping. Their energy totals reflect
different assignments of food quality.

Five-step accuracy was 79.31% then 77.84%, with 1,391 and 1,386 of
1,600 correct in the last eight. It kept all 5,576 anchors correct.
Both opposite polarities were right at 1,051 and 1,028 of 1,600 paired
times per window. At the same physical inputs, deleting the private
output leaves a middle score of 32 regardless of history. The margins
over two-step were only 3.78 and 2.84 percentage points. The planned
ten-point margin over every shortcut failed in both windows.

Every intact copy had a surviving middle harvest by offer four after
the first change and by offer five after the second. Every first action
split from the unchanged control followed different intake. Schedule
100 illustrates the mechanism. At tick 36 the middle became harmful,
two harvests reduced energy from 306 to 290, high food restored it to
296, then the low offer was skipped. At tick 40 the difference from
300 was negative. The intact copy rested while its unchanged counterpart
had 324 and gathered. The unchanged comparison isolates the first
departure. There is no separate one-switch control for the second
departure. Clearing the rows also retained much of the accuracy.
Short-term energy feedback suffices to explain this behavior.

## What changes with other cues?

The [wider search](feasibility/README.md) found one donor with
two robust thresholds when the available scents were changed.
A fixed alternating sum explained both the responses aligned with
the most recent meal and the opposite responses.

## Reproduction

From the repository root, recompute the scalar checks and compare the
tracked results, then run the adversarial and fixture tests.

```sh
Q=examples.research.duet.autopilot.lifetime.threshold
python3 -BS -m "$Q.entry"
python3 -BS -m "$Q.span"
python3 -BS -m "$Q.span" --interior
python3 -BS -m "$Q.orientation"
python3 -BS -m "$Q.order"
python3 -BS -m "$Q.live" --development
python3 -BS -m "$Q.live"
python3 -BS -m "$Q.transplant"
python3 -BS -m "$Q.strict"
python3 -BS -m unittest -v "$Q.test_threshold"
```

Append `--replay` to entry, order, live (either set), transplant or
strict to rebuild and check both disposable CPU references. Use a writable
temporary directory with room for a native build. No development
of historical populations runs. The compact [development](development.json)
and [evaluation](evaluation.json) receipts include transcript digests,
decision counts, build stamps and the common fee and damage tape.
Only native replay regenerates those full transcripts. The saved
transplant paths can also be interpreted with [the step reader](../ecology/run.py).
