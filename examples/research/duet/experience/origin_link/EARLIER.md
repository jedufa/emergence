# Which family passed on the direct connection?

This retrospective check concerns one [selected S2400 history](../opening/SHARED.md).
The [first continuous period](ALL_BIRTHS.md) with a carrier through
the end starts at 43,944. The direct connection in the
[traced surviving copy](HISTORY.md) arose 236 steps later.

The distinction comes from following three different records.
Both parents count in the family tree. Each of the child's two
memory copies follows just one transmitted parental copy. An edge
tag follows that copy only while the same nonzero sign persists.
Even an entire row deletion leaves a transmission path in the record.

| Birth step | Child | Parent donating the new edge's precursor | Side of child | First offspring |
| ---: | ---: | ---: | ---: | ---: |
| 42,859 | 124328 | 123481 | 0 | None |
| 43,562 | 126442 | 125543 | 0 | None |
| 43,944 | 127546 | 126438 | 0 | 44,198 |
| 44,180 | 128238 | 128098 | 1 | 44,253 |

Each of these four copies gained a +1 link from 0 to 2 on material
already carrying the same other four tags. The first three rows
are the first aligned births of the three observed periods, followed
by the focal birth. These four cases share ancestry. Other births
can acquire the comparison during an existing period.

At 43,944 the child received the new link on a copy from 126438,
side 1. Its other copy came from 126833, side 1, without that link.
The latter copy came from **side 0 of 126438**. It also passed through
127972 side 0 and 128098 side 1 to 128238 side 1, where the link
appeared again alongside a movement edit. The earlier carrier's
first child came 18 steps after that second gain.

All 508 final agents have both 127546 and 128238 in their family
trees. Zero of their 1,016 memory copies trace through 127546.
All 1,016 trace through side 1 of 128238. Only 987 still carry its
direct-link tag, including 949 in aligned agents. This does not
establish which native policy or trait alleles survived, or why
a particular transmission spread.

There was **one earlier point edit at this site** among all copy paths
to either census. At 42,666, 123750 side 0 gained the link without
the necessary inputs. Its contributing transmission to 123783 side 1
at 42,678 shrank from three units to two, deleting the link. At
57,600, 83 copy paths in 46 agents pass through that transmission.
At 72,000 none do. This search excludes lines lost before both censuses.

## Reproduce

From the repository root, use the shared recording containing
`events.bin`, `states.bin` and `ledger.csv`. The output directory must be new.

```bash
python3 -BS examples/research/duet/experience/origin_link/earlier.py RAW OUT
```

`edits.csv` lists all direct-site point edits through 44,180 on the
two censuses' incoming paths. `family.csv` follows both copies of the
named relatives, including lost lines. The dated columns count
pedigree descendants (`family`), transmitted copies (`paths`), distinct
agents carrying those copies (`owners`), and copies retaining a
direct-link tag originating in the listed birth and side (`retained`).
For the restriction to aligned agents see `diff/tags.csv`.
