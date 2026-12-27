# The connection appeared before the recovery was reliable

Within the same starting population we observed two [different
births](EXTENSION.md) that changed C−2B into C−B. Replacing future
food fields soon afterward often killed the population. By tick
64,800 both selected histories survived all 24 replacements. At that
date every continuation also survived without any new mutation,
provided the third reading remained available.

At each date we resumed the factual history, then forked privately
onto the same 24 new food fields. Each row gives the initial number of
agents and how many of the 24 fields supported life through 72,000.
The unedited populations used ordinary point draws in the first
history and varied point draws with mask 853 in the second. Frozen
retained normal inheritance and stopped both native and extra-memory
mutation after that date. Third also replaced the third energy reading
by the second at scoring.

| Earlier birth, step 57,601 | Agents | Ordinary | Frozen | Frozen third |
|---|---:|---:|---:|---:|
| 58,500 | 15 | 0 | 0 | 0 |
| 59,400 | 26 | 14 | 24 | 0 |
| 61,200 | 189 | 23 | 24 | 0 |
| 64,800 | 273 | 24 | 24 | 0 |
| 68,400 | 465 | 24 | 24 | 0 |

| Later birth, step 58,289 | Agents | Varied | Frozen | Frozen third |
|---|---:|---:|---:|---:|
| 58,500 | 39 | 1 | 2 | 0 |
| 59,400 | 43 | 12 | 24 | 0 |
| 61,200 | 55 | 10 | 22 | 0 |
| 64,800 | 163 | 24 | 24 | 0 |
| 68,400 | 405 | 24 | 24 | 0 |

**The first tested date reaching 18/24 with no new mutation was
59,400 in both histories.** Both stayed above that threshold. With
mutation continuing, the first dates were 61,200 and 64,800 respectively.
Neither history ever reached it when the third reading was replaced.

The second history illustrates why a single apparent turning point
can mislead. With continued mutation, 12 survived at 59,400 and only
10 at 61,200. At 61,200 stopping mutation gained 13 fields and lost
one. The comparisons are descriptive. A later switch leaves fewer
ticks in which to die. A change of food field can also break the
relationship between historical observations and future conditions.
These two selected histories cannot establish a general point of no
return or the cost of mutation in other populations.

[Plan](TIMING.md) · [all 730 cases](timing/episodes.csv) ·
[paired differences](timing/summary.csv) · [driver](timing.cpp) ·
[reader and alternate control](timing.py)

There are 720 new conditions and ten intact original-field controls.
All ten original endpoints were byte-identical by SHA-256 to their
respective unbroken replays. The second build matched every treatment
on the first new field and all ten controls. Two attempts to compile
the alternate were terminated before running any of those controls.
After compressing completed working records and checking the retained
bytes, the same compilation and controls succeeded. The original 730
observations were retained unchanged.
