# From an empty founder strand to a seven-tick decision

The one [blank survivor](BLANK.md) completed 72,000 ticks without any
links or motor changes being supplied by growth. In this **selected
example** blank means zeroed new loci. The input sign, the ordered
interpreter, native forager and right to grow to twelve were supplied.
At the risk increase, 509 of 512 agents had structural depth at least
seven. In the last three mild windows the signed response was +15.79%.
The challenge with the seventh sign replaced died after 802 ticks.
Both neighboring replacements lasted 14,400 ticks.

Replay it directly from the empty strands with the following command
from the repository root.

```bash
python3 -BS examples/research/duet/experience/headroom/replay.py --arm blank --index 22
```

All 28 intact windows matched before the [post hoc inspection](BLANK.md).
At the first hard decision 482 animals had twelve prior signs. Of these
75 gathered under the positive seventh sign and did something else
under the negative sign. The smallest qualifying ID was 172666, then
380 ticks old. It actually received a negative sign and rested. Replacing
that one sign by a positive one made it gather.

## The physical record

Both inherited strands trace back to copy 1 of founder 177, through
374 and 375 transmissions. They share 365 of those transmissions,
most recently copy 0 of agent 167026 at tick 55,314. Their total is
384 distinct transmission events. This is considerable shared ancestry.
These are the histories of two whole memory strands. Other parts of
the animal's ancestry can differ.

| Final copy | Proposals | Applicable | Actual point edits | Growth | Shrink | Width | Nonzero addresses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 109 | 108 | 108 | 17 | 5 | 12 | 67 |
| 1 | 111 | 110 | 110 | 17 | 5 | 12 | 69 |

The shared strand first reached width seven at tick 10,251. Several
links of the final path were still missing then. The following table
follows one contiguous path through zero-based units 0 to 6. It gives
the tick at which a now nonzero allele last left zero and stayed
nonzero. Values may have changed afterward. The listed episodes are
shared by both copies. Only one of the motor coefficients is shown.

| Tick | Child ID | Component of the final path |
| ---: | ---: | --- |
| 4,252 | 9526 | Sensor on unit 0 |
| 10,331 | 26838 | Link 5 → 6 |
| 10,959 | 28733 | Link 1 → 2 |
| 15,026 | 41620 | Gather output on unit 6 |
| 16,326 | 45790 | Link 3 → 4 |
| 18,956 | 54439 | Link 4 → 5 |
| 28,663 | 85753 | Link 0 → 1 |
| 32,437 | 97698 | Link 2 → 3 |

The links were acquired out of path order. The last of these six
appeared 22,186 ticks after this ancestral strand first reached width
seven. This does not date the first functioning policy in the world.
The partner strand, competing motor weights and context also matter.

## What breaks the decision?

The chosen animal had depth eight and three structural paths of
length seven. The first visits units 0, 1, 2, 3, 4, 5, 6. The second
visits 0, 2, 3, 4, 5, 6, 10. The third visits 1, 2, 3, 4, 5, 6, 10.
Removing each of their twelve distinct components separately from
both copies, with the other eleven signs and native scores fixed,
gave the following outcomes.

| Single component removed | Under negative sign | Under positive sign |
| --- | --- | --- |
| None | Rest | Gather |
| Sensor 0, 0 → 1, 1 → 2, 4 → 5, 5 → 6, outputs 6, or 0 → 2 | Rest | Rest |
| 2 → 3 or 3 → 4 | Gather | Gather |
| 6 → 10, outputs 10, or sensor 1 | Rest | Gather |

Every single removal of one of the six contiguous links abolished
the sign-dependent switch in this decision. So did deleting 0 → 2,
even though that link lies off the contiguous path. A component can
affect shorter histories and shift the background score. Removing it
does not isolate one dynamically independent route.

The archived `blank/` folder contains the full census, the two ordered
ancestries, the exact components and all contributing nonzero addresses.
The Python verifier reconstructs each strand from zero, checks the
confirmed native decisions and interventions, and regenerates the
tables. The new findings describe a selected successful decision and
cannot explain why 47 of 48 blank populations died.
