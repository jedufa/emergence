# A strand reached ten more generations, then disappeared

[Prediction](PLAN.md) · [Aggregate checks](chains.json) · [Earlier census](../README.md)

Among the fourteen children born when retaining a reading enabled
immediate parenthood, nine became parents themselves. Six transmitted
the affected parent's donation onward. One such copy reached **50
distinct later individuals over ten further generations**. Its 52
transmissions include two extra copies in recipients reached through
both sides. No copy of that particular donation survived to the last
census through that birth.

| Test | Children | Became parents | Passed affected donation | Longest chain after the child | Passed partner donation |
|---|---:|---:|---:|---:|---:|
| One earlier reading changed | 14 | 9 | 6 | 10 | 7 |
| Private history rebuilt from the last six | 9 | 7 | 4 | 9 | 6 |

Every donation in these groups was nonempty. The other parent's
longest chain after a stale-reading case reached 19 generations.
In the first group two children had a descendant who became a later
parent in the same list. Neither path transmitted the affected copy
to that later parent. The analogous count for the reset cases was
one genealogical link and zero continuous donations. Both predictions
in the plan were supported. These comparisons concern the route
through the specified child. The parent could transmit the same
sequence through other children.

Four parent-child edges appear in both tests, giving 19 distinct
edges in total. None of the four shared children had descendants
at the endpoint. Neither parental strand survived through any of
these births to the final census, even for the children who became
ancestors of all 487 survivors. Their genealogical links continued
through descendants who later passed on other strands.

## Same-tick comparison

Twelve of the fourteen children shared their birth tick with other
births outside this group. Across 39 such control children, giving
each focal case equal weight and splitting its control weight across
its time matches, the controls became parents 47.9% of the time.
Eight of twelve focal children did, or 66.7%. The advantage was
18.75 percentage points. For onward transfer of the affected copy,
the matched comparison was 50.0% versus 42.0%, averaging both sides
of control births. Two solitary cases remain in the full census.
Endpoint genealogy gave 33.3% versus 32.6%. End-of-challenge copy
retention gave 0% versus 1.0%.

The seven matched reset cases had 23 controls. Becoming a parent
was more frequent in these cases (85.7% versus 40.5%) but endpoint
genealogical survival was less frequent (14.3% versus 31.9%).
The groups are small, related and selected by changes at a particular
choice. Location, opportunities and inherited policy can differ
even within a tick. This is no estimate of the long-term reproductive
benefit of memory.

The [script](run.py) propagates labels forward. A second calculation
works backward from births and the endpoint, requiring the same
number of transmissions, maximum chain, last birth and endpoint
recipients. The parent study documents the reproduction commands.
