# Does the third-row diagnostic hold on the same 16 fields?

After inspecting all the [row comparisons](rows.csv) on the original
field, take the only index with both directions in the copy origin,
zero-based row 2. Restrict to that exact origin and all 16 fields
from the [existing paired study](PLAN.md). The intact and full
withdrawal outcomes on these fields are already known. Do not treat
this as a new independent test and do not compute another p value.

Use the same third-row removal and its complement, starting at
57,600, on each field. Repeat both original controls for the same
field and require exact agreement with case0.csv. Preserve all final
counts, durations and digests, including any disagreement in either
direction. This checks how much of the observed full-withdrawal
pattern a single physical index recovers. No change in controller
formula or choice of particular alleles within that index.
