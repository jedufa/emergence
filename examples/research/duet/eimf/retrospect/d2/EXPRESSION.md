# When an edited rule can change a choice

[Pre-analysis plan](EXPRESSION_PLAN.md) · [Graph census](CENSUS.md) ·
[Paired search](expression.hpp) · [Reader](expression.py)

A mutation can change a formula without changing anything the organism can
do in this world. The census deliberately tries a broad range of inputs.
This second scan checks how far the world actually lets the change travel.

## Every accepted edit

The scan covers all 68,396,061 accepted edits in the slow-change four-row
arms across 1,536 origins. It follows each edited child from birth alongside
a copy of its parent table with the child's initial state, energy and offers.
The comparison stops at the first differing action.

- **31,061,565** edits gave identical actions under the broad offer rules.
- Of the **37,334,496** others, **1,614,743** could be distinguished only
  if the paying sign could change without an intervening blank. These edits
  occurred in 1,396 populations. An organism could consult the edited field
  without making a different choice. That happened in 228,092 of these cases.
- Among the remaining **35,719,753**, the placement queue erased **236,240**
  before the first turn. Another **1,119,727** had fewer observed turns than
  the shortest potentially distinguishing sequence. In **13,009,152**, turn
  count alone could not explain the lack of a different observed action.
- The other **21,354,634** entrants made a different choice. At that first
  choice, 1,759,935 took good food and 2,951,650 refused bad food that the
  parent copy would have taken. Another 7,767,084 missed good food and
  8,875,965 took a losing offer. A blank also counts as losing when gathered.
  The four immediate energy differences are +7, +9, −7 and −9.

The broad census counts 245,945 displaced before acting. That total includes
9,705 already classified as impossible to distinguish in this environment.
Birth proposals are ordered, even when placed in the same tick.

## How to interpret a failure

The direct product of the two tables tracks the two current rows and the
paying sign since the last blank. There are at most 48 such combinations.
Every path starts on food and forbids consecutive blanks. The first search
holds the paying sign fixed until a blank. If no path distinguishes the
tables, the second search permits arbitrary payments on signed turns.

An impossible distinction stays impossible if deaths and eviction remove
more paths. A shortest sequence gives a **lower bound** on the turns required.
The search ignores energy death and competing births. Some surviving
sequences may be very rare. There is no estimate of the probability of
experiencing the sequence in the body and crowd that history supplied.

No effect after the first disagreement can be read from these shadow
choices. [Matched future experiments](../timing/README.md) separately run
both alternatives. Immediate energy gain and long-term family persistence
can point in different directions.

## Cross-check

The two complete methods matched by origin on birth count, edits, changes
of rule, consultations of the altered bit among gains, different actions,
birth-tick losses and continuous families at cutoff. The ordered digest of
these totals is `e6b76acdf734218244fd94aa9034be147cac558942402153ee577754ff3ea7b7`.
The two searches share the original life observer. Their independent part
is rule classification and aggregation. Neither digest establishes that
the underlying simulator is free of defects.

Run `python3 -BS -m examples.research.duet.eimf retrospect expression --jobs 2 --details`.
Use `--start 7000984 --count 1` for one origin. The full command also
reports each historical panel separately. Counts describe edited births.
They are not independent samples of evolution.
