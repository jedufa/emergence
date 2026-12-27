# Delaying the extra birth changed timing but did not restore survival

The [one-step reservation](vacancy_plan.md) failed its rescue criterion.
Preventing the extra birth on step **32,437** delayed extinction by
**175 ticks**. Both reservations still ended in extinction. The remote
birth mattered for the next action of parent 97001, but its early
timing was unnecessary for extinction by 72,000 in this world.

## What changed

We replayed the [previously selected family](CHILDLESS.md) from zero,
seed 3670150464. Only the intact branch keeps the original birth edit
in 98034. All other branches revert it. No branch forces any action.
On the turning step the allocator in a disposable copy of the serial
kernel saw one reserved slot, two slots in reverse order, or its
unchanged scan. It retained the usual order of local proposals. From
the next tick on, it used the default scan everywhere.

| Branch | Slots used on step 32,437 in birth order | Living then | 97001's next action | End step | Living at end |
| --- | --- | ---: | --- | ---: | ---: |
| intact | 496 | 512 | Rest | 72,000 | 455 |
| first, edit prevented | 253, 496 | 512 | Gather | 58,221 | 0 |
| reserve253 | 496 | 511 | Rest | 58,396 | 0 |
| reserve496 | 253 | 511 | Rest | 58,396 | 0 |
| swap | 496, 253 | 512 | Gather | 58,221 | 0 |

In all four prevented branches, every pre-existing agent chose the same
action on the turning step. Agents 96747 and 98034 died. Child 98040
was born at site 208. The two-birth branches also produced child 98041 at
site 697. In those branches, 97001 and 97548 ended at energies 53 and
138. With either reservation they retained 68 and 153. No other existing
agent's end position, balance or health changed between these branches.
The carrier's last gather still left food 46 and waste 60 at site 858,
compared with 53 and 53 intact.

In **both reservations**, on step **32,438** the same two parents
produced 98041 at site 697, just as in the intact world. The primary
reservation even put that child in the intact array slot, 253. Parent
97001 rested and contributed 15, finishing at 53. In both two-birth
branches the parent gathered seven and ended at 59. The same parents
next reproduced together at 32,466 there. Birth time can change mutation
draws even for identical parent and child numbers.

## Where the trajectories separated again

The first later choice difference between intact and either reservation
among agents present before the intervention was at **32,455**. The first
such difference against prevention without reservation had been 32,438.
After seeing that contrast, a short additional replay examined agent
97980 in intact and reserve253. Both copies had 82 energy at site 864.
The intact agent rested and retained 82. The other gathered five and
finished at 86. At the end of the preceding tick, local food and waste
were 61 and 33 versus 62 and 32. Those are pre-update quantities. No
specific input has been isolated as the cause.

Ignoring the carrier's own differently timed death and array slot
numbers, the first later lifecycle disagreement was at **32,476**.
Both histories assigned ID 98182. Intact used parents 97385 and 97901
at site 408. Reserve253 used parents 97193 and 98081 at site 960.
Matching a later agent number alone would have compared different families.

Changing the slot order alone preserved all **166,550** later lifecycle
events in the two-birth comparison. Both one-birth branches agreed on
all **168,317** later events. These comparisons retain step, event type,
agent, parents and site. In each comparison all 15 later observation
windows agreed, but **zero** complete state snapshots matched byte for
byte between the differently placed branches. Slot numbering remains
in the native state. We did not prove equivalence of every unsampled
decision.

The original allocator and the temporary allocator with interventions
disabled did match byte for byte. Each of the two historical controls
matched at all 21 snapshots, 9,068,376 bytes for intact and 7,740,924
for prevention. These include the native row and living memory data.
Both also reproduced all 28 earlier observation windows. This one
selected case cannot estimate prevalence, establish a separate mechanism
for every later change, or tell us what would happen if this pair never
reproduced. Withholding the vacancy delayed their birth by only one tick.

## Reproduce from the repository root

Use Python 3 and a C++20 g++ compiler, one worker. The [driver](vacancy.py)
builds the [observer](vacancy.cpp) against the original source and a
temporary copy. No changes are made to the installed kernel. The first
five evidence tables came from the full runs. The post-inspection
`detail.csv` came from the shorter replay ending at 32,945. The driver
now emits all six from the full replay. The final command independently
checks those detail rows by stopping early.

```bash
p=examples/research/duet/experience/prospective
python3 -B "$p/vacancy.py" vacancy
python3 -B "$p/vacancy.py" vacancy --check
python3 -B "$p/vacancy.py" vacancy --detail
```

The offline `verify(folder)` function and `--check` use the Python
standard library. They validate the original controls, arrival records,
event accounting, all ten pairs and the six recorded file digests.
Removing the last row of any table or changing a single recorded
food quantity caused verification to fail.
