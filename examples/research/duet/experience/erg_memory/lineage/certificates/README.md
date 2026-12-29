# Ten survival outcomes from pair counts

This implements the [lineage plan](../PLAN.md). The input is one
sample size, ten survival counts and 45 pair intersections. All
quantities concern the same assigned origins, including early deaths.
The search requires complete margins. It cannot fill a missing edge
by assuming independent survival.

## What the proof checks

Each of the 1,024 binary patterns has a column of 56 integers. The
first is 1, followed by the ten bits in order B C F XB XC XF WC RC WF
RF, then their pairwise products in combinations order. B is the
least significant bit of the pattern index. An integer witness is a
sorted list of pairs giving a pattern index and a positive number of
origins. All unlisted cells have count zero. The checker adds the
columns with these multiplicities and requires an exact match to the
verified observations.

For a lower endpoint let $g_i$ be the contribution of pattern $i$
to the desired statistic. The certificate gives integer weights $w$
and a positive integer scale $q$. For every column $a_i$, including
patterns absent from the witness, check $w\cdot a_i \le q g_i$.
For the observed totals $b$ this proves the lower bound
$\lceil w\cdot b / q\rceil$. For an upper endpoint apply the same
argument to the negative statistic and reverse the sign. This works
for signed differences as well as counts.

Each output has `bounds` from the two inequalities and `attained` from
the two integer examples. An endpoint is sharp if those values agree.
The field `sharp` requires agreement at both ends. A gap stays open.
Each example describes one possible allocation under these 56 totals
alone. Examples for different endpoints may be incompatible with each
other. No identities or individual histories are recovered.

## Reading the quantities

* `robust_C` requires success in C, WC, RC and XC and failure in
  F, WF, RF and XF. `robust_F` reverses those requirements.
  `robust_C_minus_F` bounds their difference directly. Each suffix
  `_no_blank` further requires failure in B and XB.
* `C_X_without_WR` counts XC successes with WC and RC both failing.
  C itself is unrestricted. The same definition applies to F.
  `all_ten` and `any_success` range over all ten conditions.
* Within C or F, the paired alterations WR, WX and RX give simultaneous
  losses or gains relative to the ordinary outcome. For example
  `C_WR_losses` requires success in C and failure in WC and RC.
* Across C and F, each of W, R and X has two common directions
  (`losses`, `gains`) and two opposed directions (`C_loses_F_gains`,
  `C_gains_F_loses`). Their respective sums give `same` and `opposite`.
  Adding the sums gives `both`, while subtracting the second from the
  first gives `signed`. Each quantity is optimized directly. For W the
  signed count must equal the sum of (C − WC)(F − WF).

## Run from the repository root

After all pairs are available, search with SciPy. Use `--record` once
to create the absent certificate file. Omit it for a fresh search
without writing. The integer checker and its replay need only Python.

```sh
d=examples/research/duet/experience/erg_memory/lineage/certificates
python3 -B "$d/search.py" --record
python3 -BS "$d/bounds.py" > "$d/bounds.json"
python3 -BS "$d/test_bounds.py"
python3 -B "$d/test_bounds.py"
```

The optional search test enumerates every possible table for a small
three-bit parity example embedded in ten conditions. For use in Python,
`bounds.observed(cohort)` returns the ordered totals from a verified
`analyze.Cohort`. Alternatively, pass `bounds.margins(size, codes,
singles, intersections)` lists in any code order, with intersections
ordered by `itertools.combinations(codes, 2)`. Use the resulting
`inputs` with `bounds.verify(search.solve(inputs), inputs)` for a new
search or `bounds.saved(inputs)` for exact replay of the saved proofs.
