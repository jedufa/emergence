# Is the comparison useful because of the timing of the food?

This is a conditional, post-discovery test in the same four selected
populations as [assignment](ASSIGNMENT.md). We have seen that the
0,1,2 comparator arose in seed 4130827752, that its triangle mattered
in new food fields and that 139 aligned agents did not guarantee
survival when we withdrew the accompanying movement edit. Assignment
is running. We have seen some row counts but have not tabulated the
matched intake effects. No alternate food calendar in these four
challenge populations has been tested here.

Keep the intact decisions, live memory growth and population dynamics.
Use **all four origins × the same six new fields as assignment**.
Rebuild the source to 57,600 from scratch. Change only how the food
field assigns spoilage from then through 72,000. At each site, hold
risk at 384/1024 in every condition.

* Two streams. Each parity of the tick has its own persistent food
  state, as in the original experiment. Require every observation
  including the matched-group statistics to agree with the intact
  arm of assignment.
* One stream. The food state now persists across consecutive ticks.
* Three streams. The food three steps earlier now has a stronger
  relation to current food than food two steps earlier does.
* Fresh draw at every site and tick. Given an independent uniform
  draw, current private information cannot predict that draw.
  This is a negative control for selection of profitable actions.

Each persistent stream uses blocks of eight observations, a site and
phase specific offset and the original draw addresses. Changing the
number of streams changes elapsed block duration, the addresses used,
and the temporal structure. The fresh control uses a separate draw
address. The observer retains its original two-step reference, so
counts of comparators and paired decisions have identical definitions
in every condition. No agent sees any of the observers' information.

For each trajectory report the realized signed harvest minus its
uniform reassignment expectation per eligible gather, computed on
each actual state using [the fixed groups](ASSIGNMENT.md). Report
the numerator, denominator and missing groups. Also report total
births, duration, and survival. Under independent draws expect a
near-zero immediate advantage. A positive effect with one stream is
possible because its food state two steps ago also predicts current
spoilage. No outcome cutoff, p values or composite win. Repeat the
two-stream observations in this build. No claim about adaptation to
the alternate schedule from birth. The selected populations and
fields are reused across conditions. A null result where no one
expresses the test circuit is uninformative.
