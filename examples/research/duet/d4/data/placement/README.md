# Does alignment of founding pairs matter?

**Exploratory opening diagnostic.** All but one of the 128 indexed pairs
begin as neighbors in the same 2×2 quality patch. The exception is slot 34.
No pair starts with enough energy to reproduce. A one-column shift splits
every indexed pair across patch boundaries, while leaving 127 of the
254 possible opposite-sex neighbor pairs in a shared patch. Which partners
share quality changes. Vertical shifts retain the indexed alignment.

We moved only the quality lookup by one column, one row or both, wrapping
at 32. Each founder kept its own map, actors, calendar and all random
streams. These diagnostic copies end at tick 4,800 or extinction. The
unchanged offset reproduced all 80 opening digests and both censuses.

| Quality shift | Pilot occupied at 4,800 / 16 | Discovery occupied at 4,800 / 64 | Discovery wins / losses vs original |
| --- | ---: | ---: | ---: |
| None | 5 | 26 | — |
| One column | 2 | 19 | 6 / 13 |
| One row | 7 | 25 | 8 / 9 |
| Both | 5 | 26 | 10 / 10 |

Across the discovery panel, a horizontal shift reduced jointly safe indexed
pairs from 7,054 to 6,130. Among **all** neighboring opposite-sex pairs,
13,184 started on two safe sites under either horizontal phase. In 31 of
64 histories the opening endpoint changed across the four placements.
Nine established in all four, 24 in none. The difference in the horizontal
comparison disappeared when both axes shifted. This supports sensitivity
to exact placement. It does not isolate a universal benefit of sharing
an initial patch, because individual exposure and neighborhood also change.

[Pre-decision census](alignment.csv) · [All 320 openings](openings.csv) ·
[Build and timing](receipt.json) · [Replay](../../placement.py)
