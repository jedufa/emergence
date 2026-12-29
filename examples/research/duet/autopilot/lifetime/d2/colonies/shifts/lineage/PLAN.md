# How did one exact controller arise?

Follow the already identified final rank draw in slow, active pool
6000001, genome 878175086299854945. This is a retrospective case study
of one selected pool. Fix the following before a new ancestry replay.
Use the normal timing of [sim.cpp](../sim.cpp), SHA-256
`18496b80ee3dbd561db3e6cd239ee28d1c695c4467617a86d801824b3861c629`.
Require byte equality of the three complete ledger lines, including the
histograms, counters, ranks and draws. Number founders 1 through 256,
then children by proposal order. A birth on tick t can first act on t+1.
Count a displaced newborn as born even if it never occupies a slot at
the end of a tick.

Trace all births, removals and parent links. Find every entry into and
exit from each of the two [exact classes](../theory/exact.py), fixed
rule or better and arbitrary feedback. Check accepted tables against
behavioral observers. Count origins, recurrent appearances, losses,
residence, survival to the final census and shared ancestry. Separate
recurrent edits on a shared background from distinct founder families.
Include one-bit reversions and complete returns to a prior table on the
path of the final draw. Compare its ancestry with the two earlier draws.
For each accepted edit in its ancestry check for a change in reachable
actions under arbitrary signed outcomes with single blanks and record
the eight-history [paired assay](../archive/probe.py) score.

Trace the actual decisions of the final draw and the first exact
ancestor on its path, plus the first exact birth in the whole pool.
Distinguish a hidden switch from food evidence. Record the sign each
state prefers, predictions across gaps, successful and harmful harvests,
choices, energy, births and removal. For harmful harvests that update
both sign and rule, test the next return in a copy retaining the new
sign and old rule. Keep subsequent inputs matched until this query.
Show how often retaining the old rule changes the answer and its value.

Evaluate distinct genomes on the path on 128 common random tapes,
including all four starting sign and rule combinations per tape.
Use 256 signed offers with independent fair cues, a single blank with
probability 1/5 between adjacent offers and a common uniform integer
0 through 15 per blank. Flip rule for draws below 0, 1 or 8, then
update sign as in the source. Use private MT19937-64 streams seeded
from 852314000000 through 852314000127. Keep original voluntary
actions, birth energy, death and costs, with no division, replacement
or mutation in evaluation. Compare with simple hold, always flip and
change-mode-after-loss policies, each starting preference and each
applicable starting mode. Include direct reversion of the first exact
entry edit on the terminal background if valid.

Report net energy including the lethal cost, mortality and accuracy
on first offers after blanks with missed choices counted wrong. Compare
the first exact entry to its parent, and the final draw to the
corresponding reversion, with paired 95% resampling intervals over
tapes including their balanced starting conditions together. Expect
the entry to improve net energy more under slow than under independent
rules. These comparisons estimate voluntary physical utility under
specific schedules. They cannot establish why a carrier reproduced,
attribute selection to particular edits, or show independent evolution.
