# Two different reasons survival can outlast an edit

## A misleading recovery after restoring marked sites

After the [one-time joint edit](ENCODINGS.md), all nine populations
reached tick 61,200. Restoring the original allele at every still-marked
interval site gave 3/9 survivors. Restoring the companion sites gave
7/9. Restoring both gave **1/9**, field 4060030590, with 479 agents
at the end. [All 27 reversions](data/episodes.csv) are retained.

The [first follow-up](EXCEPTION.md) found that 174 of 475 agents
already had a positive recent output immediately after restoration.
Replacing the third reading with the second killed every tested
continuation. With ordinary mutation the restored population survived
on one of twelve new fields. With new mutation stopped it survived
on four. [Endpoint records](exception/episodes.csv)

This initially looked consistent with evolution replacing the help.
There was a simpler explanation. Suppose an allele was flipped from
−1 to +1 and later gained a step to +2. It had lost its mark by the
time we restored unchanged sites. Without the flip, the same mutation
would have produced zero. The restoration had left +2 in place.

## Replaying the same transmissions without the original edit

We tracked [parallel strands](SHADOW.md) starting from the unedited
alleles, using the actual parents, inheritance draws, mutations,
clipping and row deletions of the edited history. These passive records
could not affect decisions. This asks what the same pedigree would
carry. A world without the intervention could have produced a different
pedigree and different resources.

At the exceptional withdrawal, 344 of 475 agents differed between
restorations, 284 at rest or gather weights. Installing the parallel
copies reduced the 174 positive recent outputs to **five**. Substituting
only the two row-1 motor positions for rest and gather did the same.
[Differences by field](shadow/residual.csv) · [censuses](shadow/frames.csv)

| At 61,200 | Original 9 | Same 9 frozen | Exception on 12 new fields | Same 12 frozen |
|---|---:|---:|---:|---:|
| Restore marked sites | 1 | 0 | 1 | 4 |
| Install parallel unedited copies | 0 | 0 | 0 | 0 |
| Replace just those two positions after restoring marks | 0 | 0 | 0 | 0 |
| Put the two residual positions back on parallel copies | 0 | 1 | 3 | 2 |

Frozen means no new mutations after the fork. The reciprocal intervention
sometimes restored survival, but failed on the original exceptional
trajectory with ordinary mutation. [Every continuation](shadow/episodes.csv)
matters. This exception does **not** show that evolution replaced the edit.

## Two recoveries without even a surviving recipient family

In the [64-recipient tests](FOLLOWUP.md), I on 4216032844 and IR on
4216043781 ended with 492 and 412 agents respectively. Counting ancestry
through either parent, every recipient family disappeared by ticks
58,189 and 58,361. No final agent descended from anyone edited at
57,600. Every one of the 1,808 surviving extra-memory strands passed
through the same unedited parents and a naturally mutated copy in
child 171459. The [independent reconstruction](ancestry/README.md)
checked 53,565 births. This is a shared event across two histories.

[Private continuations](detour/episodes.csv) from 61,200 used the same
field plus eight others. With ordinary mutation the two populations
survived on 9/9 and 5/9 fields. Replacing the third reading by the
second yielded 0/9 in each. Stopping new mutation yielded 9/9 in both.
An edited agent can affect who finds food, mates or gets a birth slot
before its entire family disappears. These two examples motivated
[testing the original population with no edits at all](UNEDITED.md).
