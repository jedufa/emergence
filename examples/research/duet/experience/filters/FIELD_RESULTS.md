# Alternative food fields for the sixteen highest-ranked populations

The [selection and protocol](FIELDS.md) were fixed after seeing the
[forecast](../origin_link/FORECAST.md) results on each population's
original field and before these eight new fields. This is a challenge
of the **same sixteen populations** at tick 57,600. Every one sees the
same eight alternative keys. No new origins enter the comparison.

We regenerated each world from its original founder seed. The digest of
the opening, the full archived state record at 57,600 and all 36
measurement rows matched for each replay. This includes the original
two-reading and third-reading copies and the intact challenge. We then
used a separate copy of the unchanged challenge entry for each new
field and treatment. Only the food-field key changes between fields.
The restricted member of each pair substitutes the second most recent
balance B for the third most recent C at scoring. The clocks, world
keys, mutation rules, interleaving, risk, action rules and population costs
retain the forecast settings.

## Survival at 72,000

Rank is by exact pre-challenge carrier fraction. The fixed cutoff is
one third, so ranks 1–7 qualify. Seed breaks the tie at ranks 15 and
16. The original column shows intact success on the already known
field. The last two columns count successes in the eight new fields.

| Rank | Origin seed | Carriers / living | Original | Intact | Restricted |
|---:|---:|---:|:---:|---:|---:|
| 1 | 4084612339 | 417/512 | yes | 8/8 | 0/8 |
| 2 | 4081773987 | 409/512 | yes | 8/8 | 0/8 |
| 3 | 4080338684 | 382/512 | yes | 8/8 | 0/8 |
| 4 | 4087128151 | 371/512 | yes | 8/8 | 0/8 |
| 5 | 4086999135 | 338/512 | yes | 7/8 | 0/8 |
| 6 | 4086305674 | 332/512 | yes | 6/8 | 0/8 |
| 7 | 4082144908 | 200/512 | no | 0/8 | 0/8 |
| 8 | 4081451447 | 138/512 | yes | 8/8 | 0/8 |
| 9 | 4084418815 | 105/512 | no | 1/8 | 0/8 |
| 10 | 4084547831 | 56/511 | no | 0/8 | 0/8 |
| 11 | 4085692848 | 52/512 | no | 0/8 | 0/8 |
| 12 | 4087515199 | 26/512 | no | 0/8 | 0/8 |
| 13 | 4085531578 | 21/512 | no | 0/8 | 0/8 |
| 14 | 4088192533 | 19/512 | no | 0/8 | 0/8 |
| 15 | 4082596464 | 18/512 | no | 0/8 | 0/8 |
| 16 | 4085870245 | 18/512 | no | 0/8 | 0/8 |

**Intact survival was 54/128, and no restricted copy survived.** Both
members failed in 74 pairs. The seven flagged populations accounted for
45 successes in 56 intact challenges and the nine below the cutoff for
9 in 72. Each alternative field supported six or seven intact
populations. All restricted populations were extinct by 1,505 challenge
ticks. These are paired outcomes on selected populations. Sixteen
populations and eight common fields do not give 128 independent starts.

## The two errors persist across fields

* The original false alarm, rank 7, went extinct in all eight intact
  continuations within 853–1,639 challenge ticks. In the archived
  forecast census 192 of its 200 carriers had a C−A output.
* The original miss, rank 8, reached the endpoint in all eight intact
  continuations, with 452–512 living agents. All 138 carriers had
  C−B outputs. Even the longest restricted copy lasted only 1,125
  challenge ticks.
* Ranks 9–16 contributed one intact success in 64 continuations.
  Rank 9 ended with 512 living agents and 36,512 challenge births
  under key 4060020397. The same population failed within 1,504
  ticks on each of the other seven keys.

The outcomes of ranks 7 and 8 therefore recur under every additional
field tested. No threshold on higher carrier prevalence alone can fix
both of those errors. Rank 9 shows that changing the field can still
change the result. The composition of [the three comparisons](RESULTS.md)
is an exploratory clue. C−A combines two steps, while C−B isolates the
older one. The populations also differ in many other ways. The
restriction acts on every use of C, so this comparison cannot attribute
the gap in survival to a particular expression.

## Verification

Run the following from the repository root with `ROOT` pointing to the
extracted archive directory containing both `origin_link` and `filters`.
Verification uses only Python's standard library.

```bash
e=examples/research/duet/experience
python3 -BS "$e/filters/test_fields.py"
python3 -BS "$e/filters/fields.py" "$ROOT/filters/fields" --verify
```

For generation use a new `filters/fields` directory under a root containing
the corresponding `origin_link/forecast` data. Omit `--verify` and use
`--jobs 2` with g++ and C++20. The program inserts the additional branches
in a disposable copy of the forecast driver. It always reads the exact
counts in `forecast/res/origins.csv` for ranking and checks the selected
counts against the archived source states.

`panel.csv` has 100 rows per population, first the 36 controls and then
the four intact and four restricted windows for each alternative field.
The verifier checks controls, source digests, key order, timing, ancestry
and demographic accounting. Outside observation-only counters it
requires matching windows until a score changes. In `res/`, `episodes.csv` gives all 128 paired
outcomes and first divergences, `populations.csv` gives survival masks
in increasing field-key order, `groups.csv` gives the population groups
and `fields.csv` breaks those groups out by field. Some groups overlap.
