# A change in inheritance usually preserved which growth rule won

[Growth results](../GROWTH.md) · [Registered tests](PLAN.md) · [Additional bounds](BOUNDS.md) · 28 December 2026

**At least nine in ten disagreements kept the same winner** when
we changed inheritance during the challenge. This held for all three
pairs of growth rules. Start with an origin where exactly one of
two rules survived. Changing inheritance can leave the same winner,
reverse it, or produce a tie in which both succeed or both fail.

Ordinary transmission uses a single intact strand from each parent.
The exchange condition can switch the donated strand independently
by row. Development is unchanged within each rule. We used the
15 paired survival counts among the six conditions, measured on the
same 8,192 fixed simulated origins. The records include developmental
deaths, the original 38-origin pilot and repeated conditions. Each
origin counts once. No new fields or independent replications.

| Growth pair | Disagreed before exchange | Same winner | Reversed | Became tied | Minimum same |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blank and copy | 231 | 210–217 | 0–7 | 7–21 | 90.9% |
| Blank and fresh | 212 | 193–200 | 0–7 | 5–19 | 91.0% |
| Copy and fresh | 239 | 217–226 | 0–9 | 4–22 | 90.8% |

Each range is the tightest possible from the total, six survival
counts and 15 intersections **alone**. For a fixed pair the number
retaining its winner minus the number reversing is known exactly.
It is 210, 193 and 217, respectively. If one more origin reversed,
one more would have to retain its winner, leaving two fewer ties.
This explains the linked endpoints in the table. Extremes for
different pairs need not occur together.

## What passed, and what remains open

* The [original prediction](PLAN.md) required twice the signed count
  to exceed the number of original disagreements. The three margins
  were 189, 174 and 195. Removing all 131 positions touched by a
  cross-role key leaves margins of at least 58, 43 and 64.
* Of the origins where all three rules did not agree, 341 split under
  intact transmission and 340 under exchange. The sum of within-rule
  flips was 61, so the planned lower bound on identical split patterns
  was 280 of 341. The full bounds give **282–321 of 341**. The strict
  majority prediction passed.
* The later prediction of fewer than 10% reversals passed for all
  three pairs. There need not have been even one reversal within any
  given pair. The exact tables also allow 0–26 origins that succeeded
  only under exchange. The prediction that some were unique to
  exchange is **inconclusive**. There were rescues relative to the
  same growth rule, which is a different question.

## Other quantities the summaries constrain

| Number of assigned origins | Range |
| --- | ---: |
| Succeeded in any of the six conditions | 343–380 |
| Succeeded under one growth rule only, allowing either law | 252–343 |
| Succeeded in only one condition | 0–55 |
| Succeeded under all six | 0–12 |
| Changed at least one result under exchange | 28–61 |
| Succeeded under ordinary transmission only | 0–29 |
| Succeeded under exactly one law | 0–55 |
| Succeeded under both laws for at least one common rule | 314–352 |
| Succeeded under both laws with no common rule | 0–16 |

The per-rule results concern populations and selected histories.
This survival comparison cannot show an inherited decision, individual
learning or a general advantage of exchange.

## How to verify every bound

For each of 64 possible survival patterns, record its contribution to
the 22 totals and to the desired count. Each lower bound uses a weighted
sum of the known totals that never exceeds the desired count on **any**
pattern. The upper proof uses the opposite sign. Add those inequalities
and round with exact integer arithmetic. The saved proofs include one
integer example attaining each endpoint. Each such example satisfies
all 22 observed totals. The examples establish what is possible.
They are not observations of the six outcomes of any specific founder.

[Matched counts and planned calculations](results.json) include
conservative signed bounds. [Sharp bounds](bounds.json) use all 15
edges at once. All 28 endpoints have [proofs](certificates.json).
The checks include a synthetic case in which two events both equal
a third event but are mutually exclusive.

From the repository root, recompute the two results without an optimizer.

```sh
d=examples/research/duet/experience/erg_memory/exchange
python3 -BS "$d/stability.py" | diff - "$d/results.json"
python3 -BS "$d/bounds.py" | diff - "$d/bounds.json"
python3 -BS "$d/test_stability.py"
python3 -BS "$d/test_bounds.py"
```

With SciPy available, run `python3 -B "$d/search.py"` for a new search
and `python3 -B "$d/test_bounds.py"` for the additional synthetic search
test. Search may find different examples at the same extrema. Every
proposed solution must still pass the integer checks.

[Time alive](TIME.md) asks a different question about how long
populations lasted, including those that eventually failed.
