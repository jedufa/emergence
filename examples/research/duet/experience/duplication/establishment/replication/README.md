# Does a brief reduction in the mating threshold replicate?

**The direction repeated. The survival result fell short of the
planned replication criterion.** We lowered the energy requirement
for each parent from 60 to 54 for the first 512 decisions, then
restored it. On 192 new keys, 40 ordinary worlds (20.8%) and
53 worlds with a lower opening threshold (27.6%)
survived through step 4,800. The difference was 6.77 percentage
points. There were 30 gains and 17 losses, with 23 keys surviving
in both conditions and 122 in neither. The two-sided exact sign
test on the 47 discordant pairs gives p = 0.07894. The [protocol](PROTOCOL.md)
specified p < 0.05. This result leaves the magnitude and reliability
of any survival benefit uncertain.

The [first study](../README.md) found a larger difference of 11.33
percentage points. The comparison here uses only the 192 new pairs.
The two tests are reported separately.

### Earlier births and later survival

| Outcome in the [paired comparison](data/paired.csv) | Always 60 | 54 through 512 | Gains | Losses |
|---|---:|---:|---:|---:|
| Birth by 512 | 189 | 190 | 1 | 0 |
| Alive at 512 | 166 | 166 | 11 | 11 |
| Any nonfounder became a parent by 2,400 | 172 | 176 | 9 | 5 |
| Two nonfounders reproduced together by 2,400 | 146 | 149 | 21 | 18 |
| Alive at 2,400 | 50 | 62 | 34 | 22 |
| Birth after closure | 49 | 60 | 32 | 21 |
| Child born after closure became a parent | 47 | 58 | 32 | 21 |
| **Alive at 4,800** | **40** | **53** | **30** | **17** |

In the first 512 decisions [total births](data/worlds.csv) rose from
11,110 to 16,274. The median rose from 33.5 to 41.5 births per
world. By the end of that interval, the number of living worlds
was identical in the two conditions. Eleven keys changed outcome in
each direction. Between 513 and 2,400 the number still producing
offspring rose from 80 to 90. Only survival at 4,800 was tested.

### Where reproduction failed

Under the ordinary rule 142 populations died before the change to
rest-only mating. Of those 142, 139 had offspring, 122 had a
nonfounder become a parent, and 96 had two nonfounders reproduce
together. Only 30 continued to have children after step 512, the
maximum founder lifetime. Median extinction was at 698.5 and the
median interval from last birth to extinction was 374.5 decisions.
The interval starts at zero for the three without births. None
of the 142 placed a nonzero signed copy.

Two features of the original losses recurred in these different
ordinary histories.

* **Individual energy.** Of [4,171 children born by 512](data/lives.csv)
  in these 142 worlds, 1,633 (39.2%) never reached 60 alive at
  mate selection. This was the largest single group that failed to
  reproduce. Energy exhaustion accounted for 1,470 of those deaths.
  In the first panel 2,087 of 5,128 (40.7%) never reached 60.
* **Spatial separation.** After the last birth, the [most frequent
  barrier](data/tails.csv) in 97 of the 142 worlds (68.3%) was that
  each sex still had a sufficiently funded agent but no such pair
  was adjacent. The first panel gave 126 of 181 (69.6%). Another
  38 of the 142 most often had one sex left, six lacked a funded
  agent of each sex and one had a tie.

These are descriptions of agents and worlds selected by subsequent
extinction. They do not isolate what would happen if the engine
changed movement or mating distance. Easing early reproduction
also changes which descendants and encounters can occur. These
short runs cannot tell us whether that benefits a later memory
calculation or challenge survival.

### What was held fixed

This is a replication on disjoint founder keys using the same engine
and habitat as the [first comparison](../README.md). Every key was
given each condition. The memory input remained energy alone.
The only change was a lower threshold for both parents through
decision 512. Founder policies remained random, parents still paid
15 each and newborns started at 30. Gatherers or resting agents
could mate through 2,400. The gate admitted only resting agents from
2,401 onward. The threshold had already returned to 60 on decision
513. The simulation stopped at extinction or step 4,800.

The [protocol](PROTOCOL.md) was written before these paired runs.
The 192 keys also occur in the [sensor study](../../outcomes/PROTOCOL.md).
No outcome determined which keys to include. The 192 ordinary
controls here overlap with that study's energy-only arm and must
not be counted as additional independent origins there.

### Checks and reproduction

The [complete records](data/panel.csv), [lifetime counts](data/cohorts.csv)
and [summaries](data/details.json) follow the conventions in the
[first study](../README.md#table-conventions). The same [observer](../early.cpp)
and [audit](../audit.py) record both arms. Every 16th key starting at
index zero and the final key were replayed with alternate compiler
settings and mating implementation. [All 26 checks](data/alternate.csv)
matched the original builds exactly on every recorded field. The
384 main histories covered 711,632 world ticks, and the checks
added 64,359. All simulation ran serially on CPU.

From this directory on little-endian Linux, with Python 3.10+ and a
C++20 GNU compiler, the first command verifies the tables without
running simulations. Subsequent commands reproduce all 384 histories
and 26 alternate checks serially, then compare every output file.

```bash
set -eu
python3 -BS replicate.py
work=$(mktemp -d)
python3 -BS replicate.py --replay "$work/repeat"
diff -r data "$work/repeat/main"
```

An optional [control](compare.py) accepts the completed sensor panel
as a CSV. It compares early counts and prefix digests in all 192
energy-only histories against the unmodified controls here. For
worlds already extinct at 4,800 it additionally checks eight counters
and the terminal snapshot. It uses no outcomes of the changed
threshold. This control is separate from the paired test.

```bash
python3 -BS compare.py ../../outcomes/data/panel.csv
```
