# Matched experiences and physical value

29 December 2026 · [Protocol](PLAN.md)

These details were fixed before opening
the ledgers. Every comparison uses the assigned colony as its unit.
The same new tapes are shared by all endpoint genomes. Start at
state zero with 64 energy. Rest costs one. Gathering good food nets
six and gathering anything else nets minus ten. A lethal action counts.
After death no more decisions count. No reproduction or mutation on
the assessment copies. The controls pay the same action and maintenance
prices. Extra memory is unpriced, as during selection.

## First prediction

Generate 64 independent schedules with Python random.Random(7312901).
Draw the initial sign and pause rule with randrange(2), negative and
stay first. First present eight independent fair signed offers. Use
32 pauses, drawing a duration uniformly from six through nine for
each. At each pause draw a rule change with randrange(16)==0, then
a single opposite payment with randrange(8)==0. Apply the new rule
once at the end of the pause. Offer twelve fair signs before the next
pause. Only the first payment can be wrong. The longer intervals
between gaps and the unfamiliar durations both change. The primary
score sums energy changes over all 64 lives. Separately report survival
and the number of correct scheduled responses to first returns.
An absent draw contributes no gain, survival or correct choice.

## Second prediction

Make 64 paired cases, the product of two initial signs, two initial
rules, four lengths (6, 7, 8, 9), two probe orders and two scoring
orders. Use four pairs of negative then positive offers and three
clean pauses, each followed by four more such pairs. Then insert a
pause followed by the food that the old rule predicts will pay.
One branch keeps the rule but this single meal is misleading. In the
other the rule changes persistently. Both pay the same penalty if
the cell eats. No controller sees a branch label.

Offer both signs in the selected probe order without any intervening
pause. Then test both signs in the selected scoring order. Insert
another pause and test both signs again. Repeat once more. Use the
same duration for every pause in a case. A pass requires the initial
harmful gather, a further voluntary gather on either of the two probes,
and all six subsequent scored actions correct on each branch. The
first and third pairs require opposite decisions in the two worlds.
The middle pair requires identical decisions. Score choices as
they happen. Later ticks cannot rescue a miss. Report opportunities,
probe errors, deaths, and branch-specific scores separately. This
tests a bounded distinction. A success does not by itself show the
cell kept the old rule after an isolated exception.

## Comparisons and mechanism

Audit the full inherited machine against two reconstructions from its
last two cue and rise records (factual, or masking rises at hypothetical
rests), silent feedback, an unrelated fair rise on gathering signed
food and a sham. Use matched false observations between branches.
Compare with the immediate six-state rule, a rule requiring two
consecutive unsuccessful meals, and one that ignores just the first
outcome after each pause. These are isolated benchmarks. No solution
is seeded. The last policy can fit in eight states, four beliefs and
four copies that mark a pause. For exact carriers or particularly
successful draws, inspect whether the initial loss changes behavior
and whether a common later state reset removes the distinction.
Do not infer selection from a hand-designed solution or assign
independent significance to each offer.
