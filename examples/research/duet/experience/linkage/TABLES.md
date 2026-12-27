# Reading the memory inheritance records

Each founder has one `seed`. The original food `field` equals that
seed. A fresh field changes only the food hazard addresses. The
[intervention](rows.hpp) changes the extra memory strand sent by each
parent, after checking the ordinary transmission. It never consults
food, the action or success.

The [origin table](data/origins.csv) holds all 1,024 starts, including
the early failures. The `original` columns are survival indicators.
Other endpoint columns are totals across four fresh fields. The
[tests](data/tests.csv) compare those origin totals. `wins` means a
larger value for the first arm, `net` is the overall signed difference
in the endpoint, and ties include all pre-challenge failures. A winner
among the four fields need not win on the origin total.

The [summary](data/summary.csv) separates original and fresh fields.
`scheduled` counts all planned combinations, `entered` counts only
actual continuations. `survival` counts living populations and `alive`
sums their final agent counts. `fields_*` counts fields with at least
one positive observation, once each. Other quantities sum recorded
events over actual exposure. Longer persistence can create more
opportunities on one arm. They are descriptive totals.

## Windows and terminal states

The numbered `windows` and `states` CSVs are canonical parts of two
tables. Concatenate in number order within each table, skipping repeated
headers. A part boundary can occur within a single origin. Each
`seed,field,arm` identifies one branch. The window counter `part` runs
from one to four. Keep every window started alive, including the last
partial window of an extinction. Only living populations continue.
There is one terminal row per branch, whether alive or extinct.
The [record hashes](data/records.json) cover every part. The
[alternate-build receipts](data/checks.csv) describe complete replayed
pairs of tables for each control entrant, including their headers.

| Window column | What is counted |
| --- | --- |
| checked_copies | Original donor and native inheritance checked before the intervention, two per birth |
| eligible | Shared rows after row zero across both transmitted strands |
| joint | Transmissions where at least two such rows were shared |
| switched | Eligible packets chosen for replacement, even if identical |
| changed | Replacements where at least one physical value changed |
| loci | Total individual physical values changed |
| copies | Transmitted strands with any physical change |
| mosaics | Changed strands different from **both** parental memory strands, counting width and physical values |
| expressed | Children with a changed signed input, signed active link or summed motor coefficient, against ordinary inheritance from these same parents at this birth |
| audited_children | Sampled decisions by children counted as expressed, including repeats over an individual's life |
| scores | Audited decisions with any change to the memory score vector |
| choices | Audited decisions changing the winning action |
| food | Audited decisions changing whether to gather |
| third_paths | Children with a structural path of at least three units to a motor contrast |
| exposure | Sum of current expressed widths at all decisions |
| paid | Actual personal width charges, one energy unit per payment |
| ticks, decisions, births | Elapsed steps, decisions and births during this window |
| active | Living agents at this window's end |

Silent changes only the reserved nonexpressed positions in a chosen
row. The `copies` and `mosaics` definitions concern memory strands,
excluding the separate silent size counters. `third_paths` is a
structural upper bound on usable depth. Cancellation, clipping and
lack of input variation can prevent an actually useful signal.

The [ordinary decision observer](../growth/field.hpp) samples when
the zero-based absolute tick modulo 19 equals seven. The unswitched
comparison replays that child's **own observed history** through the
unmodified inherited circuit from that birth. It keeps native inputs,
ties, other agents and the accrued history fixed. It cannot say which
balances or neighbors would have occurred on a separately evolving
branch. `scores` can include a common shift of all actions. The earlier
`altered` column tracks a separate input restriction that is off here.
The `checks` and `probes` family belongs to the ordinary observer,
which tests substitutions in past balances. It is separate from the
new inheritance comparison.
