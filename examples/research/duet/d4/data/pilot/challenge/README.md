# Does a stationary refuge need private history?

[All 95 corrected tests](challenges.csv) have 10 parent populations
from seven distinct founders. For each entrant the replay produced
the original opening, challenge entry and intact terminal states. All
nine persistent-quality entrants survived both a permanent displacement
and complete removal of the private score contribution. Only seven
survived the ordered shifts and six survived permuted shifts. These
are correlated observations, conditional on reaching the challenge.

**Correction.** The first [diagnostic run](superseded.csv) applied
`keep=1` alone. The recurrence route can skip replay at width one even
when that row has a self-link. The [corrected harness](../../../refuges.cpp)
also requests replacement of the newest observation with itself, forcing
a one-reading reconstruction even at width one. The diagnosis changed
13 of 95 rows, all latest-only variants. The permuted latest-only case
for hidden 1130100413 changed from extinction to 254 survivors. Use only
the corrected rows. Neither reference world outputs nor the designed
three-row witness use the defective intervention. The separate
[individual harness](../../../subjects.cpp) checks the correction against
a direct computation from zero for every scoring event.

Autopilot selected 1130130379 and blind comparison 1130115396. The
[alternate fields](alternate.csv) took the first from 72,000 ticks to
1,043. The second remained extinct. These are repeated starts with
the same founding keys. [Source](receipt.json) · [Cost](elapsed.json)
