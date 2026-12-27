# Preserve a failed assumption in the first-decision trace

The initial compile included a second main function. The trace now
includes the original opening driver under a renamed entry point and
the spare observer on its own. The first 596 scheduled comparisons
ran in order. The next comparison stopped on a check requiring
*every* differing row to have passed through a parent. The error
was at seed 3954842236, copy mode, on the assertion
`tag.who && tag.hops`. The unprocessed suffix has no results from
that attempt. The [primary panel](../PLAN.md) does not use this observer.

The original assertion was too broad. A child can receive an older
spare and write a fresh terminal in the very same birth. The terminal
must be silent. Other rows can already affect an action. Keep the
writer check. For a row with zero transmissions require the current
agent to be its writer and the row to be terminal. Restoring it in
the actual controller and adding it to the blank alternative must
preserve **all seven scores** on each respective side.

Restart at comparison index 596 with identical keys and the original
4,800-step stopping rule. Keep the complete prefix. On retry the
offending child, ID 4102, was born at 2,287 with a fresh terminal.
At decision 2,296 that row passed the new checks. A row written by
2678 at 1,790 had reached **both** parental strands after three and
four transmissions. Either inherited copy alone turned rest to gather
on the child's real history. Removing just one left the other in
place. The trace repeated under random signs. This prompted the
[subset check](SUBSETS_PLAN.md). The observation is selected and
says nothing about population benefit.

All 1,024 decisions or unchanged histories are now recorded. The
first 596 came from the initial trace, the remaining 428 from the
corrected observer. A separate subset audit stopped at 3950325014,
random signs. Its reader compared a raw driver row with a CSV row
that also contained seed and mode. The driver receives those keys
as input. We restored the two columns in the reader, as the primary
runner already does. Replaying all 24 multi-row cases under the
alternate build then matched all stored cells, both endpoints and
every previously measured single-row swap.
