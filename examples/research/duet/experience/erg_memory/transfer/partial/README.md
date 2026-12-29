# Four panels settle the copy lead outside the pilot

[Registered comparisons](../HALVES.md) · [Earlier schedule blocks](../../lineage/blocks/README.md) ·
[First 2,048](../EARLY.md) · [Integer certificates](proof.json)

Among the 8,154 origins outside the pilot, **at least three more
consistently favored copy growth than fresh wiring**. The earlier
counts allowed a tie. The result concerns one fixed assignment
schedule. The 131 positions touched by shared keys across roles
could still matter. The counts neither locate the advantage within
development or the challenge nor establish learning or field transfer.

This interim analysis uses only the completed, audited
[blank](../data/half_b.json), [exchanged blank](../data/half_xb.json),
[copy](../data/half_c.json) and [exchanged copy](../data/half_xc.json)
control panels at the 5,120 cut. They cover 174,080 condition rows
on a prefix of the same 8,192 origins. The next panel failed.
No partial counts, later completions or retries enter this check.
The method for handling the missing intersections is retrospective.

## Consistent wins and turnover

A consistent copy win requires survival under ordinary copy growth,
both separate withdrawals of marked wiring and exchange at births,
with failure under all four corresponding fresh conditions. Reverse
the roles for a consistent fresh win. Count developmental deaths as
failures. Left and right denote zero-based positions 2,048–5,119 and
5,120–8,191, respectively.

| Group | Consistent copy | Consistent fresh | Copy minus fresh |
|---|---:|---:|---:|
| Left 3,072 | 27–45 | 16–33 | −6 to 29 |
| Right 3,072 | 26–49 | 11–30 | −4 to 38 |
| Both together | 64–90 | 36–63 | 1–54 |
| Outside the 38 pilots | 86–117 | 48–83 | 3–69 |
| All 8,192 | 88–119 | 48–83 | 5–71 |

The strict lead outside the pilot passes. The two halves must jointly
match the older counts. Adding their separate lower bounds would give
−10 and miss the positive result. The two earlier post-pilot blocks
contribute +8 and −6 to +7. Adding those to the **joint** range gives
the 3–69 lead. Fourteen of 20 earlier ranges on the last 6,144 narrowed.

A law succeeds if at least one of blank, copy or fresh survives
under it. “Only” compares these two laws. The stronger exchange
test also requires failure under all four withdrawals. “Sole”
requires exactly one exchange condition to succeed and every other
condition to fail. The three reading substitutions cannot rescue an
ordinary failure here. Only one such survival occurred on the full
schedule, already among ordinary blank successes.

| Group | Exchange only | Ordinary only | Either direction | Net exchange | Stronger | Sole |
|---|---:|---:|---:|---:|---:|---:|
| Left | 0–9 | 0–12 | 0–21 | −6 to 1 | 0–9 | 0–9 |
| Right | 1–7 | 2–7 | 3–14 | −3 to 3 | 0–7 | 0–7 |
| Both together | 1–15 | 2–18 | 3–33 | −9 to 4 | 0–15 | 0–15 |
| All 8,192 | 6–25 | 7–27 | 13–52 | −9 to 5 | 4–23 | 4–23 |

Both directions are certain on the right. The left could have zero
turnover, so the prediction for **each** block remains open. The
stronger prediction remains open on both sides. Equal ranges for
the last two columns do not imply identical successes.

### A short proof for the right block

B, C and F denote ordinary survival under blank, copy and fresh
growth. Prefix X means row exchange at challenge births.

* All 53 B successes belong to the 55 XB successes. XB and B share
  16 and 15 successes respectively with C, and eight each with F.
  Thus of the two additional XB successes, exactly one belongs to C
  and neither belongs to F. One escapes all ordinary successes.
* Across both blocks, 84 origins succeeded under both F and XF.
  On the left, XC overlaps F five times and XF four. At least one
  of 45 F successes missed XF, so at most 44 were shared there.
  At least 40 must be shared on the right.
* On the right let k count XF successes outside F. There are 42 XF
  successes, so k ≤ 2. There are 45 F successes, leaving 3 + k
  outside XF. At most k − 1 of these lie in XB, since XB overlaps
  F eight times and XF nine. At most k lie in XC, which overlaps
  each ten times. At least 4 − k ≥ 2 miss every exchange condition.

## Survival of ordinary winners under further tests

The first retention measure counts ordinary survivors also surviving
both withdrawals. The second additionally requires survival under
exchange. The table shows the difference in retention rates, copy
minus fresh, in percentage points. The bounds use the two counts
together, with the original winners as denominators.

| Group | Copy winners | Fresh winners | Both withdrawals | Also exchange |
|---|---:|---:|---:|---:|
| Left | 57 | 45 | −4.56 to 22.46 | −11.58 to 23.39 |
| Right | 59 | 45 | −1.39 to 25.39 | −4.78 to 32.05 |
| Both together | 116 | 90 | 5.48–12.26 | 1.42–16.70 |

Each block separately could favor fresh on both measures. The
prediction of a copy lead in each remains open. Yet **at least one
block must favor copy on both measures**. Choose either measure in
each block. Write c and f for the retained copy and fresh counts
and use subscripts L and R for the two blocks. Clearing denominators
and summing the two resulting numerators gives

    45(cL + cR) − 57(fL + fR) − 2fR ≥ 45×88 − 57×68 − 2×38 = 8.

The stricter copy count across both blocks is at least 88. The less
restrictive fresh count is at most 68 overall and 38 on the right.
A nonpositive choice in each block would contradict this inequality.

## Duration

The planned duration predictions about substitution remain untested
at this cut. As a secondary check, consecutive differences of the four
nested logical tick totals identify B, XB and C. Within blank growth
the common development time cancels. Ordinary minus exchange contributed
**+55,190** challenge ticks on the left and **−20,883** on the right.
Allowing up to 14,399 ticks for each one-sided survival leaves common
failure ranges of −60,002 to 98,387 and −20,883 to 7,915. Neither
fixes the sign among populations that died both ways.

## Verification

Each half has 1,024 possible binary survival patterns. Their unknown
nonnegative integer frequencies satisfy 41 equations per half (size,
ten survival counts and 30 pair intersections). The other 15 pairs
remain free **within** a half. Their sums across both halves must
match the known last 6,144. The resulting 97 equations couple the
two tables. Every endpoint has a rational weighted inequality checked
on all 2,048 columns, plus an integer table matching all equations and
attaining the rounded bound. Separate endpoints can require different
tables. The ranges use these counts only and have no sampling model.

Run from the repository root with standard Python.

```sh
p=examples.research.duet.experience.erg_memory.transfer.partial
python3 -BS -m "$p"
python3 -BS -m "$p" --json
python3 -BS -m unittest "$p.test_partial"
```

[Search](search.py) optionally regenerates proofs using SciPy with
`python3 -B -m "$p.search" /path/to/absent-proof.json`. Equivalent
integer examples can differ. The [verifier](certificates.py) uses
only integer arithmetic on the saved certificates. Rechecking private
receipt bytes is separate from checking the public projections.
