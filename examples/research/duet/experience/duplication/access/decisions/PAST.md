# A single new connection can reveal which of two pasts occurred

Both histories below appeared in Emergence. The first belonged to
agent 171456 at step 57,605 on field 4082144908. The second came
from agent 173979 in a different population at step 57,600. We put
both histories through the **first** agent's controller, holding
the native scores fixed. Each column of scores refers to that
private calculation.

| Balances, latest first | Old gather | Old attack | New gather | New attack | New winner |
| --- | ---: | ---: | ---: | ---: | --- |
| 34, 28, 36 | 1,243 | 1,338 | 1,435 | 1,146 | Gather |
| 34, 28, 29 | 1,243 | 1,338 | 1,243 | 1,338 | Attack |

The old controller had five signs, **positive, positive, negative,
positive, negative**, for both sequences. It could compare the
latest change (+6) and the one before that (−8 or −1). It used
only their signs in voting. Both histories therefore gave the same
score for every action and attack won both times.

We gave the spare a copy of the unit reading A−B and one positive
incoming connection from that unit. The input arrives one step late.
So on these sequences the spare reads (A−B) + (B−C) = A−C.
It sees −2 in the first case and +5 in the second. With the
[relative output rule](RESIDUAL.md), disagreement with the original
raises gather by 192 points and lowers attack by 192. We recomputed
all seven actions with the original tie rule. See the [worked
scores](worked.csv) and [native margins](native.csv).

This is a possible edit on a selected controller. No observation
shows that an agent actually acquired the edit or that both
histories were possible at its site. The second history tests
sensitivity to earlier energy at fixed present energy. It does
not supply the second agent's actual choice.

## How often did this happen in the comparison?

We used the [recorded plan](PAST_PLAN.md), all 54 archived sides
from one founder, and the [pooled histories](../../../linkage/pivot/histories/REPLAY.md)
from 243 other source populations. Eighteen sides had no spare
capacity. The remaining 36 included 22 distinct combinations of
expressed circuit, native margins and observed sequence. Of the 36,
24 had a different recorded history matching the length, latest
balance and **all** old signs. Twelve had no such match.

| Edit on the added unit | Proposals | With a match | Changed the observed choice | Split the spare sign | Split the winner | Changed the observed choice and split the winner |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sensor or incoming | 2,160 | 1,440 | 202 | 147 | 90 | 62 |
| Output | 2,520 | 1,680 | 230 | 0 | 0 | 0 |

Splitting the winner means at least one matched alternative gives
a different action from the recorded sequence **after** the edit.
A motor-only edit reads an existing sign. It cannot separate
histories with the same old signs even though it can change an action.
Among the input edits, 90 winning splits covered ten distinct
combinations and five agent IDs. Sixty of the 90 involved 171456.
Counting each distinct combination once leaves 50 winning splits
in 1,320 proposals, 720 with a match. These related proposals are
not independent discoveries. An absence of matches on a limited
set of histories cannot show that no distinction is possible.

Run `python3 -BS past.py` here to check the [per-side counts](past.csv)
and the [first matching example](past_examples.csv) for every split.
Group numbers identify the combinations above. Positions start at
zero for the sensor, then one through five for links from units zero
through four. The representative seed and agent are taken after
projecting the sequence to the available length. The dense calculation
independently distributes output weights and checks each witness
against the sparse recurrence.
