# Separating the schedule resolved a close comparison

[Roadmap](../../../../../../../ROADMAP.md#start-here) ·
[Full study](../README.md) · [Plan](PLAN.md) ·
[First cut](cut2048.json) · [Second cut](cut792.json) ·
[Pilot](PILOT.md) and [results](pilot.json)

**At least 86 of 141 copy-only wins survived all three challenges to
that result.** At most 84 origins consistently favored fresh signs.
The difference is positive on this fixed schedule. Without the 38
pilots, an exact tie is still possible. The stronger claim that copy
always leads outside the pilot remains open.

An origin consistently favors copy if all four copy branches survived
and all four fresh branches failed. Those branches use ordinary
operation, withdrawal of all marked placements, withdrawal on row
three only, and exchange of rows at births. Reverse both requirements
for a consistent fresh win. A population dying during development
counts as a failure. The [entry test](DEVELOPMENT.md) explains why
these counts cannot locate when the advantage arose.

## How the evidence narrowed the answer

| Available survival counts | Consistent copy wins | Consistent fresh wins | Copy minus fresh |
|---|---:|---:|---:|
| Unsplit 8,192 | 78–121 | 37–86 | −8 to 84 |
| First 2,048 separated | 81–120 | 43–86 | −4 to 77 |
| First 792 also separated | 86–119 | 47–85 | 1 to 72 |
| Pilot also separated | 86–119 | 47–84 | 2 to 72 |
| Remaining 8,154 after excluding the pilot | 84–117 | 47–84 | 0 to 70 |

The 2,048 cut sharpened 25 of the 46 original ranges. The 792 cut
sharpened 32 relative to the unsplit totals. Accounting separately
for the exact pilot distribution sharpened six more relative to
the 792 cut. The lower bound of 86 is 61.0% of the original 141.
Without the pilot it is 84 of 138. Excluding any success on either
blank branch gives 63–109 consistent copy wins, 31–82 fresh and a
difference of −10 to 69, including pilots. A lead under that extra
restriction is unresolved.

| Disjoint part | Ordinary copy-only wins | Consistent copy | Consistent fresh | Signed difference |
|---|---:|---:|---:|---:|
| Pilot 38 | 3 | 2 | 0 | 2 |
| Next 754 | 18 | 12 | 4 | 8 |
| Next 1,256 | 20 | 10–15 | 8–16 | −6 to 7 |
| Last 6,144 | 100 | 62–90 | 35–64 | −2 to 55 |

The last block's majority prediction passed. The strict lead
prediction for that block is open. The first 792 originally gave
14 against 4–5. The pilot information resolves the latter to four.
As a result, the early lead of ten is enough to offset even the
joint worst case of minus eight later. None of the early groups
serves as an independent replication. The full schedule includes
131 positions involved in a key coincidence across assignment roles.
The pilot exclusion does not eliminate that concern.

The overlap between broad and row-three withdrawal also varied.
Under fresh growth, the first 2,048 had only 1 of 5 row-three flips
shared with broad withdrawal. The last 6,144 had 14 of 17. Under
copy the corresponding counts were 3 of 5 and 6 of 12. These small
denominators are one reason to avoid treating the direction of the
full comparison as a general property of new environments.

## The reading sometimes bought time even in populations that died

Within each growth rule we subtracted logical ticks under substitution
of the second most recent balance reading for the third from ordinary
ticks. Development cancels. All nine disjoint contrasts were positive,
as predicted. The first cut also gave positive results on its
combined first 2,048 (399,038 blank, 663,538 copy and 444,088 fresh).

| Disjoint part | Extra ticks under blank | Extra under copy | Extra under fresh | Lower bounds among common failures, blank / copy / fresh |
|---|---:|---:|---:|---|
| First 792 | 126,348 | 314,370 | 127,727 | −3,243 / −16,807 / **12,535** |
| Next 1,256 | 272,690 | 349,168 | 316,361 | −891 / −10,807 / −14,816 |
| Last 6,144 | 1,273,861 | 1,614,741 | 1,254,788 | −50,847 / −55,543 / −41,122 |

In the first 792 with fresh wiring, 159 populations reached the
challenge. Eight survived intact and none survived substitution.
Those eight account for at most 8 × 14,399 extra ticks. Deducting
that maximum from 127,727 leaves **at least 12,535 net extra ticks**
among the other 151, which went extinct in both versions. At least
one lasted 84 or more ticks longer with the intact reading. This
is a statement about population survival time. It need not describe
any single individual's lifespan. The subgroup finding leaves the
[failed full-schedule prediction](../TIME.md) unchanged.

## Audit

All arms are nested prefixes. We subtracted every pair intersection,
checked every repeated margin, solved for all thirteen logical work
totals and reassembled the full outcomes. The [integer proofs](../certificates/README.md)
bound all 46 measures on each block using 56 totals and every one
of 1,024 binary patterns. Every endpoint met its integer example.
Summation is valid because each block can realize its own endpoint
under these survival constraints. Examples for different measures
may be incompatible. No individual outcomes are inferred.

From this directory the saved proofs require only Python.

```sh
python3 -BS verify.py --cut 2048
python3 -BS verify.py --cut 792
python3 -BS pilot.py
python3 -BS entry.py
python3 -BS ../session.py --audit
```

The optional search for new certificates uses SciPy. In a separate
copy remove only the derived proof and cut outputs to be rebuilt,
then run the two cuts in the order shown and the pilot with
`--record`, without `-S`. Equivalent witnesses can differ.
