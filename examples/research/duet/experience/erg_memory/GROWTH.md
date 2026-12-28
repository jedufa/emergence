# The same survival total concealed different winners

28 December 2026 · [Original expansion](EXPANSION.md) · [Last 6,144 assignments](ADAPTATION.md) · [Data checks](verify.py)

On one fixed set of 8,192 simulated founders, **121 populations
survived under blank growth and 121 under fresh signs**. Only 15
survived both. Copying was best by total, with 164, but exchange of
which populations survived dwarfed the difference in totals.

With [blank growth](../duplication/spare.hpp) the new row starts
empty. Copy growth places the eligible input and incoming signs
from a previous row. Fresh growth assigns independent signs at the
same locations. None adds a new motor connection at creation. The scoring
intervention replaces the third most recent energy reading by the second
during the challenge. Exchange changes strand donation by row at births
during the challenge. The comparisons use separate branches. No
intervention changes who reaches challenge entry within a growth rule.

| Growth | Entered | Ordinary | After substitution | After exchange | Lost to exchange | Rescued by exchange |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blank | 1,842 | 121 | 1 | 117 | 10 | 6 |
| Copy | 1,841 | 164 | 0 | 164 | 13 | 13 |
| Fresh signs | 1,839 | 121 | 0 | 120 | 10 | 9 |

**One exception falsified the zero-survival prediction.** It was
already a success under ordinary blank growth. Replacing the reading
eliminated the other 120 blank successes, all 164 copy successes
and all 121 fresh successes, with no rescue. These counts overlap
across growth rules. See the [exception test](exchange/EXCEPTION.md).

| Ordinary rules | Both survive | First alone | Second alone | Neither |
| --- | ---: | ---: | ---: | ---: |
| Blank and copy | 27 | 94 | 137 | 7,934 |
| Blank and fresh | 15 | 106 | 106 | 7,965 |
| Fresh and copy | 23 | 98 | 141 | 7,930 |

The three pair counts leave the number succeeding under all three
between 0 and 15. Using these margins alone, between 341 and 356
origins survived under at least one rule. Among them between 276
and 321 succeeded under exactly one, or 80.9% to 90.2%. This tests
specialization on the fixed assignment. It cannot say which individual
changed a choice or whether another field would favor the same rule.

## Beyond the first 2,048

Subtracting all cells of the smaller tests leaves 6,144 assignments.
There were 93 blank, 116 copy and 90 fresh successes. Blank and copy
shared 19, blank and fresh 13, copy and fresh 16. The 14 admissible
three-way tables span 251–264 successes under at least one rule, of
which 203–242 succeeded under exactly one. Between 5,880 and 5,893
failed under all three. The minimum single-rule share was 203/251
or 80.9%. The strict-majority prediction passed. The copy advantage
was 23 against blank and 26 against fresh. Blank beat fresh by three.

Each cell below shows the number of successes lost and failures
rescued relative to ordinary growth in the same 6,144. The last column
bounds how many ordinary successes failed with substitution but
survived **each** available structural intervention separately.

| Growth | Substitution | Exchange | Withdraw all marks | Withdraw row-three marks | Sensitive to substitution and retained in all structural tests |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blank | 92 / 0 | 8 / 5 | unavailable | unavailable | 84–85 |
| Copy | 116 / 0 | 8 / 9 | 16 / 4 | 8 / 4 | 84–100 |
| Fresh | 90 / 0 | 6 / 3 | 22 / 7 | 13 / 4 | 49–68 |

The fresh exchange losses and rescues represent 0.098% and 0.049%
of assignments. Substitution caused more losses than any structural
change for each rule. Blank had no marked-withdrawal comparison.

### Random-input sensitivity

Sixty-six keys occur in both roles in the full schedule. In this last
segment 49 development and 50 challenge positions touch them. One
position occurs in both lists, leaving 98 distinct indices to drop
in the worst case. The single-rule majority remains ahead by at least
57 origins. None of the three net growth rankings is protected.

| Excess losses to substitution | Measured | Worst lower bound after exclusions |
| --- | ---: | ---: |
| Blank over exchange | 84 | −1 |
| Copy over exchange | 108 | 10 |
| Copy over withdrawal | 100 | 2 |
| Copy over row three | 108 | 10 |
| Fresh over exchange | 84 | 0 |
| Fresh over withdrawal | 68 | 0 |
| Fresh over row three | 77 | 0 |

These are conservative deletion bounds, not statements that the
excluded origins survived. Each dropped position can reduce a gap
only if substitution lost that success while the structural change
retained it. Blank alone has an intact success retained on substitution,
so a reversal cannot be excluded there.

## Excluding just the 38-origin pilot

Among 8,154 assignments copying beat blank by 41 (135 gains, 94
losses) and fresh by 40 (138 gains, 98 losses). Fresh beat blank by
one (106 gains, 105 losses). The exchange prediction for fresh passed
with 10 losses and 8 rescues. All-mark withdrawal under fresh lost 26
and rescued 10. Row-three withdrawal lost 16 and rescued six. The
blank substitution prediction passed with 119 losses against 10
exchange losses. Sixteen blank successes also survived with exchanged
fresh signs. This overlap is a comparison across growth and law.
The [copy tests](RESULTS.md) and their nested sensitivity stand.

## Measurement

The [fresh](data/fresh8192.json) and [blank](data/blank8192.json)
panels contributed 57,344 and 40,960 verified ERG rows. Both used the
same engine and analysis digests as the earlier copy comparison.
The source revision changed to 28ef4430de. Each index counts once.
All rates retain developmental deaths except where a conditional
denominator is explicitly given. These are exploratory matched
comparisons, with repeated conditions and no independent replication.

From the repository root run

```sh
d=examples/research/duet/experience/erg_memory
python3 -BS "$d/analyze.py"
```

The report includes the paired tables, all feasible three-rule counts
on the final segment and sensitivity to shared random keys.
