# One ordinary mutation in two surviving histories

In both [selected exceptions](../DETOUR.md), **every final memory strand
descends through copy 1 of child 171459**, born on the first challenge
step, 57,601. Neither parent received a deliberate edit. A single
ordinary mutation in that copy changed what the circuit compared.

The same keyed birth appears in two branches from the same starting
world. It is one repeated event. There is no independent replication
of its acquisition here. We selected the two branches after observing
survival and loss of edited material. The event reconstruction is
exploratory. A necessary role in survival would require an intervention.

## What disappeared

The genealogical test takes the union of the two parents' sets of
ancestors at challenge entry. It counts every path through either parent,
even if none of that ancestor's extra memory material was transmitted.
The physical check follows the actual strand selected from each parent.
These are times at the end of the indicated tick.

| Observation | I64 on 4216032844 | n64 on 4216043781 |
|---|---:|---:|
| Recipients at 57,600 | 64 | 64 |
| Births with any recipient in the family | 110 | 141 |
| Last tick alive with any strand from a recipient | 58,188 | 58,352 |
| Last tick alive with any recipient in the family | 58,188 | 58,360 |
| First tick with no surviving recipient family | 58,189 | 58,361 |
| Final agents | 492 | 412 |
| Final agents with recipient ancestry | 0 | 0 |
| Final strands passing through child 171459, copy 1 | 984 of 984 | 824 of 824 |

Each I64 survivor traces genealogically to the same four entry agents,
170492, 170573, 170807 and 171355. Every n64 survivor traces to those
four and to 170312 and 171069. The extra memory strands in both
populations trace to **one** original copy, 170807.0. These statements
cover ancestry since 57,600. They say nothing about shared ancestors
before that time, native policy loci or the effects of earlier encounters.

## What took their place

At entry just three agents expressed A−B on row 2 together with C−B
on row 3, using zero-based row indices and orienting each output by
its rest-minus-gather sign. They were 171077, 171197 and 171444. None
had any genealogical descendants at 72,000. The new comparison arose
elsewhere.

At 57,601, parents 170573 and 170807 transmitted copies 1 and 0,
respectively. Across those two memory strands, exactly one base
changed. The second strand's connection 0→3 went from 0 to +1.
Rows 0 and 1 both read the current balance A. Row 2 computed A−B.
Before the mutation, the row 3 expression in the transmitted pair
was −B − (B−C), or C−2B. The new input added B, leaving **C−B**.
The rest-minus-gather weights of rows 2 and 3 were both +4. This
explains the change in the linear range. With balances in 0…1023,
the contributing rows of the new comparison stay within range.

| Final wiring or transmission | I64 | n64 |
|---|---:|---:|
| C−B on any oriented output | 452 | 382 |
| C−B on row 3 | 433 | 382 |
| A−B on row 2 | 411 | 403 |
| Both on rows 2 and 3 | 376 | 382 |
| Both with a continuously positive 0→3 from the birth at 57,601 | 376 | 378 |
| Strands continuously positive there since that birth | 867 | 745 |

A sign can persist while dosage changes. A return to zero or removal
of the row ends that sign's history. In n64 a second origin of a
positive connection appeared in child 188724 at 70,948, leaving
19 final copies. Its paired controller already expressed both
comparisons before that change. Descending through a child, retaining
a particular sign, and expressing a comparison are distinct tests.

## How to verify

[The recorder](../check/observe.cpp) ran with the alternate opening
implementation and only the original two dose conditions. The
[Python audit](verify.py) reconstructs the recipient list and expected
edits separately, then checks the event stream, inheritance draws,
resizes, point mutations, births and deaths. All 53,565 births and
6,976,050 inherited memory bases were checked. All development and
challenge rows matched the original dose panel, as did all five
trace rows per branch and eight later snapshots against the separate
detour analysis. The [receipt](receipt.json) includes file digests,
censuses and the ancestry of positive connections. Strand digests at
the selected birth encode each signed allele as one byte after adding 3.

From the repository root, using Python 3.10+ and C++20 g++ on
little-endian Linux, run the following. Use `--out NEW` to retain
the observations, or `--check DIR` to verify a retained recording.

```bash
python3 -BS examples/research/duet/experience/filters/inheritance/ancestry/verify.py --jobs 2
```
