# Does experience change the weight of the same loss?

29 December 2026 · [Roadmap](../../../../../../../../../ROADMAP.md#start-here) · [Earlier exception study](../exceptions/README.md)

A cell can wait after a loss because of the particular scent or
the timing of a pause. A stronger test changes the order of earlier
evidence while keeping current preference, age, body, cue, recent
experience, number of gains and total energy fixed. Does the same
loss now have a different effect? Call this a confidence-like
response only in that operational sense. Require evidence of
calibration and usefulness separately. Do not infer awareness.

## New selection environments

Start 512 unselected pools 12000000 through 12000511. Use the existing
65,536-tick warmup, duplicated random founders and slow reversal rule.
Copy all live states into three eight-state branches as in the
exception experiment. Retain the 256 slots, random replacement,
birth at 128, action payments, death rules, per-birth edit distribution
and empty offer schedules. New pauses last uniformly one to five.
The first pending pause retains its old length. At the handoff the
old pause rule stops affecting payment. For each cell the paying
sign may switch before every signed offer. Empty ticks have no
effect on food. In the noisy arm the payment can independently be
inverted for that offer only. Nothing labels either kind of change.
All arms draw both coins, including for a refused offer. Branches
have the same streams until their trajectories diverge.

- Exposed. Switch with probability 1/32 and invert with probability 1/8.
- Matched. Switch with probability 121/512 and give accurate payments.
- Slow clean. Switch with probability 1/32 and give accurate payments.

For consecutive signed offers the first two have identical probability
121/512 that the apparent paying sign differs. A true switch toggles
the sign. Two consecutive independent error coins disagree with
probability 7/32. The probability of exactly one of these events
is 1/32 + 7/32 − 2 × (1/32) × (7/32). Longer histories distinguish
the environments. Voluntary sampling is selective, so realized
meal histories need not have this equality. These are experimental
nonspatial CPU populations. They do not use the historical GPU seeds.

Continue for 524,288 ticks. Record the three cumulative checkpoints
at 16,384, 65,536 and 262,144 and the endpoint, including every
extinction. Save all endpoint genotype counts and one uniform draw
per living pool. Controllers see only cue and private state, then
the sign of their own energy change. Never inject an observer's
rule into evolution. No explicit storage charge beyond the common
table. Different reproductive success changes actual edit counts.

## Frozen primary comparisons

Score one random endpoint genome per branch and pool. An absent
draw contributes zero. The primary contrast is exposed minus matched.
Predict more pools passing at least one of the strict order tests
and higher net energy on the new noisy lives in the exposed branch.
Require positive total difference, positive paired direction and
exact two-sided sign p below 0.025 for each. Keep all ties. At a 30%
non-tie rate and 65% positives among those the design calculation
gives about 93% power per comparison. The rates are hypothetical.
Do not pool different tests to rescue a miss. Report conditional
results among mutually occupied pairs. Treat contrasts to slow
clean and mechanistic screens as secondary.

Strict test. For each sign S, start at state zero and energy 64.
Use either no prefix or one offer of the opposite sign with negative
payment if gathered. Then offer S six times with either zero, two
or five empty ticks after each offer. The anchor must be gathered
and pay. The next five voluntary gathers on S must receive four
gains and one loss. Put that loss at position three for the stronger
history and four for the weaker. Both end in a gain. At the test
the cell must prefer S alone over the two signed options in both
histories. Clone each history for a rewarded versus harmful gather
of S. After reward retain the same selective preference in both.
After loss switch only in the weaker history. A second immediate
loss must switch the stronger copy too. Test each signed read without
advancing the state. Check survival and matched energy at the test.
Twelve cases per draw, each worth one, no selection on this score.
A perfectly good learner may switch away before the test or fail
this quite specific definition. Keep losses of opportunity explicit.

Physical test. Use Python random.Random(48019001), 64 new lives.
For each life draw the initial sign via randrange(2), negative first.
Schedule 192 signed offers. Before each, draw the switch with
randrange(512)<16, an inversion with randrange(8)==0 and a fair
cue via randrange(2), in order. Schedule a pause on randrange(5)==0
after each signed offer except the last. If present draw its length
with 1+randrange(5). Start energy 64. Keep the lethal choice and
count later scheduled opportunities as missed. No reproduction or
mutation on test copies. Hold different timing and new tapes for
replication. Compare the same physical prices, recent-only, masked
recent, silent, unrelated and sham feedback and adaptive competitors.
Treat an improved score as ecological adaptation until its mechanism
is independently established.
