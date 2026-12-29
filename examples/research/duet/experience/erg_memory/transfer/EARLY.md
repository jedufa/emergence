# Exchange added five survivors and lost two in the first 754 after the pilot

[Original question](../exchange/BOUNDS.md) · [Pilot](../lineage/blocks/PILOT.md) ·
[Later blocks](HALVES.md) · [Independent check](early.py)

This retrospective check uses the [earlier public panels](../data).
Count each origin once. A law succeeds if at least one of the three
growth rules survives under it. A developmental death counts as failure.
The exchange law allows a parent to switch the donated strand by row
at challenge births. It changed which populations survived in **both**
directions. The net change reversed between two adjacent blocks.

| Zero-based positions | Exchange only | Ordinary only | Net | Either direction |
|---|---:|---:|---:|---:|
| 0–37, pilot | 0 | 0 | 0 | 0 |
| 38–791 | 5 | 2 | +3 | 7 |
| 792–2,047 | 0–5 | 3–7 | −3 or −2 | 3–12 |
| First 2,048 | 5–10 | 5–9 | 0 or +1 | 10–19 |

The columns are linked. The ranges describe compatible aggregate counts,
without sampling assumptions. Repeated panels give more intersections on
the same histories. They add no origins, fields or tests of learning.

## Why four of the five needed exchange even allowing withdrawals

Write B, C and F for the sets surviving ordinary blank, copy and fresh
growth. Prefix X means exchange, W means withdrawing all marked placements
and R means withdrawing just the row-three marks. These are separate
branches. Replacing the third reading with the second left zero
survivors in all three modes through position 2,047.

For positions 38–791, subtract the pilot from the 792 totals.
If the intersection has the same size as the smaller set, every
member of that set belongs to the larger one.

1. B and XB share all eight successes. All 14 WC successes lie in both
   RC and XC, and all 18 RC successes lie in C. All seven RF successes
   lie in both F and XF. All seven WF successes lie in XF. The two
   C∩F successes belong to both WC and RF since F∩WC and C∩RF also
   have size two. They exhaust the two successes in each of XC∩F,
   C∩XF and XC∩XF.
2. C and XC have sizes 20 and 21 with 19 shared. The one C loss
   belongs to RC because 17 of 18 RC successes lie in XC. It lies
   outside WC, hence outside B since B∩RC and B∩WC each have size
   one. Both B∩C successes therefore survive XC, accounting for all
   of B∩XC. Neither of the two gains under XC belongs to B.
3. F and XF have sizes eight and ten with seven shared. Both miss B.
   Thus the three gains under XF and the two under XC are distinct,
   and all five miss every ordinary rule. The two losses likewise miss
   every exchange rule. Of the four withdrawals, only WF can cover a
   gain. It covers exactly one since six of its seven successes lie in F.

That leaves **two XC and two XF successes**, each the sole success among
all thirteen branches at its origin. The [tests](test_early.py) exhibit
a different table matching the six ordinary and exchange branches alone,
including all fifteen pair counts, with just three gains and zero losses.
The withdrawal comparisons rule it out.

## Why the direction reversed in the next 1,256

Subtract the 792 totals from the 2,048 totals. Let t count B∩C∩F.
XB misses F, and 17 of 19 B successes also belong to XB. The two
successes in B∩F thus account for all of B outside XB. Of the five
B∩C successes, 5 − t belong to XB. Since only four XB successes
belong to C, t is one or two.

By inclusion and exclusion the ordinary union has size
19 + 25 + 23 − 5 − 2 − 5 + t = 55 + t. The exchange union has size
18 + 23 + 22 − 4 − 0 − 5 = 54. XB misses XF, so there is no exchange
triple. The net change is −1 − t.

Exactly 18 − 17 − 4 + (5 − t) = 2 − t XB successes lie outside the
ordinary union. At most four more can qualify. Two of 23 XC successes
lie outside C and two of 22 XF lie outside F. Calling the extra count k,
the pair (exchange only, ordinary only) is **(2 − t + k, 3 + k)**.
All ten combinations of t in {1, 2} and k in {0, 1, 2, 3, 4} are feasible.

## Verification

From the repository root run

```sh
d=examples/research/duet/experience/erg_memory/transfer
python3 -BS "$d/early.py"
python3 -BS -m unittest "$d/test_early.py"
```

The check derives a unique anonymous histogram for the pilot and for
the next 754 (15 occupied patterns). It eliminates zero-count events.
When one event contains another with the same count, the difference
is also empty. Finally, whenever only one pattern in a counted event
has unknown frequency, subtraction determines that frequency.

For the next 1,256 the check starts from the lower `C_RX_gains` example
in the [earlier certificates](../lineage/blocks/proof_792_2048.json).
Five swaps generate examples for all ten pairs. Every example reproduces
the block size, ten margins and 45 intersections with nonnegative
integer frequencies. These are possible tables. No identities, held
rows or private records enter the check.
