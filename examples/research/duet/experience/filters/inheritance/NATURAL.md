# The birth that changed the outcome

A **single connection** made a measurable difference in a population
that had failed its original challenge. It changed which two energy
readings one newborn compared. The birth was ordinary in the original
simulator. The experiments below separately undid that change, moved
it, or supplied it as the only new mutation.

## Finding the birth

Two recoveries [lost all ancestry from the edited agents](RESTORATION.md).
They pointed toward a different solution. To look for it without any
intervention we regenerated the same world, 4082144908, from step zero
to step 57,600, then varied only the future food field. At the endpoint
we count a field as surviving if any agent is alive at tick 72,000.

| 512 new food fields on the unedited population | Surviving fields |
|---|---:|
| Ordinary mutations, full readings | **24** |
| Replace third energy reading with second | 0 |
| Stop new mutations at 57,600 | 0 |
| Stop new mutations and replace third | 0 |

[Plan](UNEDITED.md) · [all outcomes](data/unedited.csv) ·
[one surviving history from zero](history/README.md)

Among 11,523 living agents, 10,723 expressed the oriented C−B
comparison. An [additional split](SPLIT.md) on the same food histories
gave zero survival with only native policy mutation and 19 with
only extra-memory mutation. None of those 19 fields survived under
ordinary mutation. [All four branches](data/split.csv) include a
technical control on the failed original field outside the 512.
The differences can involve the entire subsequent family history.

In the 24 successful histories, [every final extra-memory copy](rare/origins.csv)
traced to entry strand 170807.0 on 23 fields and to 170573.1 on one.
No survivors descended from the ten agents already expressing C−B or
the curvature A−2B+C at entry. Nevertheless, zeroing the row-3 output
weights in three identified carriers at entry reduced survival to 0/24,
and including a fourth gave 1/24. Even just exchanging the two strands
of four agents, preserving their initial scores, left 7/24. Stopping
new mutations after 3,600 challenge steps left 23/24. These [selected
continuations](rare/episodes.csv) show sensitivity to early perturbations.
The [ancestry study](RARE.md) cannot by itself identify a necessary allele.

## One step in the circuit

The two recurrent entry strands came together in **171459**, the fifth
birth on the first step of high risk, 57,601. This was the same child
identified independently in the [two earlier family histories](ancestry/README.md).
The two parental copies each had 52 sites. The only change among those
104 extra-memory alleles at the birth was a zero becoming +1 at position
45 on the second copy. This connected row 0 to row 3.

With A the latest energy observation, B the previous one and C the next
older, row 3 would have computed C−2B in the linear range. Row 0 from
the preceding step contributes **B**, so the new result was **C−B**.
Row 2 already supplied A−B. The circuit can now compare two consecutive
changes. It computes differences from inherited wiring and observations.
No rule gave it a target formula. The task, sensors and costs were designed.

The first successful field in file order was 4200141096. Its population
fell to 12 while this family spread. At 59,466 every living memory strand
descended through the second copy of this one child. At 72,000, 728 of
792 living strands had retained a positive value without interruption.
Only 253 had always kept the exact +1. The [timeline](history/timeline.csv)
distinguishes having an ancestor, inheriting a particular strand, and
keeping its original allele. The [receipt](history/receipt.json) gives
the actual draw and the two parental sequences.

## Changing just that birth

The [first intervention](FIRST_BIRTH.md) preserved normal transmission.
Every arm matched the intended birth, including the parents and copies.
The ordinary trajectory makes the change itself. Undo sets just that
new +1 back to zero before the child's first decision. Relocation
puts it on the partner strand at the same address. This preserves the
newborn's summed alleles and scores but changes which offspring can
inherit the connection together with other sites. Isolation turns off
all new mutations at high risk and supplies just that +1. Fully frozen
turns them all off. Selection, reproduction and segregation continue.

| Intervention | 24 selected successes | First 256 new fields | Next 512 new fields |
|---|---:|---:|---:|
| Ordinary | 24 | 4 | 14 |
| Undo this change | 0 | 0 | 0 |
| Move it to the other strand | 1 | 16 | 35 |
| Supply only this change | 5 | 38 | 78 |
| Fully frozen | 0 | 0 | 0 |
| Supply only this change, replace third reading | — | — | 0 |

The first run also kept three other diagnostic fields including the
original. Ordinary survival was 0/3 there and isolated survival 1/3.
[All first-run records](birth/episodes.csv) · [first tests](birth/contrasts.csv) ·
[confirmation plan](CONFIRM.md) · [second tests](confirm/contrasts.csv) ·
[records 1](confirm/episodes_0.csv) · [2](confirm/episodes_1.csv) ·
[3](confirm/episodes_2.csv)

Each entry below counts fields where only one member of a pair survived.
The tests drop ties, use two-sided exact sign probabilities and multiply
by the number of comparisons specified in that panel. The cutoff is
0.05 after adjustment. The panels were kept separate.

| Comparison, first arm favored by a win | First 256 wins/losses | Adjusted p ×3 | Next 512 wins/losses | Adjusted p ×4 |
|---|---:|---:|---:|---:|
| Ordinary versus undo | 4/0 | **0.375, missed** | 14/0 | 0.000488 |
| Relocation versus ordinary | 14/2 | 0.01254 | 34/13 | 0.01235 |
| Isolated versus frozen | 38/0 | 2.18 × 10⁻¹¹ | 78/0 | 2.65 × 10⁻²³ |
| Isolated versus isolated with third replaced | — | — | 78/0 | 2.65 × 10⁻²³ |

The relocation row reverses the order in the first test file for
consistent direction. A relocation benefit in aggregate coexists
with losses on 13 fields in the confirmation. The 24 selected fields
would have given the opposite impression. That is why the selection
and test sets are separate.

## What those numbers establish

In this population and these conditions the naturally occurring change
can affect survival. With that connection supplied and all other new
mutations stopped, every one of the 37,997 agents surviving on the last
panel expressed C−B. All 75,994 strands retained the positive connection
from that birth. Replacing the third observation in **everyone's scoring**
removed survival. That control includes all paths using that age.
It cannot isolate the contribution of the child's row 3 alone.

With ordinary mutation, 13 of the 14 successful confirmation populations
had exclusively second-copy descent, and one was mixed. Of 35 relocation
successes, 32 had exclusively first-copy descent, two were mixed and
field 4186648896 had **no** remaining memory strand through that child.
The continuous marker follows copy 1 only. Its zero after relocation
does not measure persistence on copy 0.

Food changes give different futures to the same population. In every
ordinary replay the same reproduction key produced the same mutation.
These numbers do not estimate how often it originates. That prompted
a [separate test of new mutation draws](STREAMS.md).
