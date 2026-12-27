# The same connection appeared again in a later child

The only [varied point stream](../STREAMS.md) to survive among 1,024
fields missed the familiar mutation in child 171459. **At step 58,289,
child 171944 acquired the same 0 → +1 change on connection 0→3.**
Undoing only that change in this replay ended the population at 59,003.
The unedited trajectory reached 72,000 with 425 agents.

This is one selected case. The [selection rule](PLAN.md) was fixed
after seeing survival and before reconstructing ancestry. The reversion
shows dependence on the event in this particular history. Later
parent choices and mutation opportunities can change after the edit.
We cannot attribute the entire difference to one comparison or infer
how often it would arise in independent populations.

## Which strand reached the end?

The [earlier replay](../history/README.md) used the same developmental
seed 4082144908. At 57,600 this history switches to food field 3940316921
and changes the first word of the extra-memory point mutation key by
XOR with 853. The size, inheritance and native mutation draws retain
their ordinary keys. At 57,601 both copies of 171459 had zero at site 45.

All 850 final memory strands descended from entry copy **171355.0**.
It traces to empty founder strand 47.0 through 328 transmissions.
The surviving path went through 171837.1 at 57,917, 171928.1 at 58,203
and 171944.1 at 58,289. All 425 final agents also had 171459 in their
family trees. Neither of that child's two memory strands reached the end.

A follow-up check after the reversion found that both parents of 171944
descended genealogically from 171459. Yet **both memory strands** of
171944 traced to 171355.0. That exact sequence occurred just once at
entry. It differed from the earlier relocation recipient's donor 170573.1
at only one of 52 sites, the row 0 input (+2 versus +3). It differed from
the earlier unedited donor 170807.0 at 18 sites. This similarity does
not establish functional equivalence in another pairing.

| Completed step | Alive | Descended from 171459 | Strands via 171944.1 | Always positive | Always +1 | Agents with both comparisons |
|---:|---:|---:|---:|---:|---:|---:|
| 57,601 | 512 | 1 | 0 | 0 | 0 | 3 |
| 58,200 | 44 | 13 | 0 | 0 | 0 | 0 |
| 58,289 | 36 | 12 | 1 | 1 | 1 | 1 |
| 58,410 | 18 | 4 | 1 | 1 | 1 | 1 |
| 59,400 | 43 | 43 | 86 | 85 | 84 | 42 |
| 61,200 | 55 | 55 | 110 | 105 | 105 | 47 |
| 72,000 | 425 | 425 | 850 | 795 | 462 | 358 |

A, B and C denote energy readings from newest to oldest. In 171944,
the new connection supplied B to row 3, changing the coefficients
before clipping from C−2B to C−B. Row 2 kept A−B. Both favored rest
over gathering for positive values. At the end 355 of the 358 agents
with this pair carried an uninterrupted positive copy. See the
[300-step timeline](timeline.csv) for the other readings and counts.

## Why this change?

The [complete ranking](ranked.csv) contains 1,349 point changes with
at least one continuously unchanged final copy. Thirteen added a
specified comparison, 251 otherwise changed a row with an active
rest-minus-gather gain and 1,085 met neither criterion. Among the
first group, 171944.1 had 462 unchanged copies. The runner-up had 11.
An earlier motor change in 171928.1 had 599 unchanged copies but added
no comparison. We did not test a second site.

The newborn inherited 171885.1 and 171928.1. The reversion preserved
its other mutation on copy 0, motor site 16 changing from −1 to −2.
The two histories matched through 1,456 challenge lifecycle events
and 66,262 newborn bytes including that birth. The [varied run](varied.csv)
had 22,177 challenge births. The [reversion](undo.csv) had 556.
The other [archived controls](../streams/controls.csv) on this field
also went extinct, including the branch that supplied +1 to 171459.

## Reproduce

From repository root, use one little-endian Linux CPU, Python 3.10+
and g++ supporting C++20 and `-ftrivial-auto-var-init=pattern`.

```bash
python3 -BS examples/research/duet/experience/filters/inheritance/alternative/replay.py
```

The program compiles in a disposable tree and starts both trajectories
at zero. Add `--out NEW` to retain the recordings, or use `--check DIR`
to recheck them. Python predicts both strands at every challenge birth,
checks all five censuses and reproduces the [published](../streams/episodes_3.csv)
varied window, trace and endpoint digests. The [receipt](receipt.json)
includes the donor strands, mutation draw and both histories' hashes.
Each post hoc difference lists the physical index, the 171355.0 allele
and the earlier donor allele, separated by dots.

The initial recorder failed to compile because the name `Audit` was
already in use. Renaming it to `VariantRecord` resolved the collision
before any outcomes were collected.
