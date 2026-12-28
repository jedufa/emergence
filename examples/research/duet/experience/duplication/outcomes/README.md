# Personal outcomes helped again on 192 fresh starts

**36 populations survived with signed harvest and 37 with its sign
alone. One survived on energy alone.** A separate input reporting only
the direction of change in the individual's total energy supported 27
survivors. The input did not have to name the food event to help.

This is a CPU follow-up to the [first sensor study](../feedback/README.md).
All 192 keys differ from its 256. The [protocol](PROTOCOL.md) was
written after promising initial results. The series uses the same
two-phase ecology and physical copy rule. Every additional receptor
was unpriced. The interventions supplied an informative observation
after each tick. Evolution still had to connect it, preserve it for
the right duration and convert it into useful actions.

## All five histories per founder

The last four columns show separate continuations from each arm's
own population at step 57,600, with reproduction but no new mutation.
Each ends at extinction or step 72,000. The final three columns
alter scoring only. The actual history of each branch is still
recorded. The energy-only reference has no extra input to silence.

| Extra input | At 2,400 | At 57,600 | Intact | Replace third energy | Silence input | Replace second input |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| None | 50 | 40 | 1 | 0 | 1 | 1 |
| Net energy change | 51 | 41 | 28 | 29 | 1 | 1 |
| Direction of net change | 51 | 41 | 27 | 27 | 2 | 3 |
| Signed personal harvest | 50 | 41 | 36 | 35 | 0 | 0 |
| Sign of harvest | 50 | 41 | 37 | 35 | 2 | 1 |

A sign here has three states, negative, zero and positive. It does
not encode magnitude. Net change includes reproductive expenditure,
movement and other charges. A negative value can occur even after
a successful harvest. A third-energy replacement uses the second
balance instead of the third. The second-input replacement repeats
the latest observation in the second position. Auxiliary observations
can still contain information about an altered energy coordinate.

## What the paired outcomes support

Each extra input beat energy alone on the eight-test adjustment. There
were 27, 26, 35 and 36 gains respectively in table order, with **no
losses**. Each retained its advantage with the wider adjustment in
the [combined analysis](../paired.csv). The planned tests use every
assigned key. The 36/41 survival fraction with signed intake among
entrants alone is a different statistic.

* Comparing intake against its sign gave four gains and five losses.
  Comparing net change against its direction gave nine and eight.
  There is no established ranking or equivalence within these pairs.
* Signed harvest versus net change gave 12 gains and four losses.
  Their signs gave 14 gains and four losses. Neither passed the
  planned correction. The data support a useful personal outcome
  channel more strongly than any particular encoding of it.
* The intact signed-harvest branches had 36 surviving populations.
  Silencing this input or repeating the newest value at the second
  position left zero each. These are descriptive interventions on
  evolved policies, separate from the tests of input availability
  throughout development.
* The [raw pairs](../readings/README.md) test whether the same
  information helps when the difference is left for the evolving
  circuit to form. The [period study](period/PROTOCOL.md) changes the
  schedule from the first tick of development.

## Reproduction

The [960 records](data/panel.csv) account for **16,806,748**
development and challenge ticks, excluding repeats. See the
[summary](data/summary.csv) and [all eight tests](data/tests.csv).
Means of per-key rates in the summary count missing denominators as
zero. They should not be read as rates among entrants.

The alternate build repeated 25 assigned histories. Both builds had
to reproduce two historical controls and an earlier intake history.
Only for the two older controls are the silence columns reused for
historical mark removal. The energy comparison additionally agrees
with all 192 [early reproduction histories](../establishment/replication/README.md),
including counters and terminal states of all 152 early extinctions.

The first two commands audit stored data. The others run both builds
in a new output directory. Run from this directory.

```bash
python3 -BS analyze.py
python3 -BS ../establishment/replication/compare.py
python3 -BS run.py /tmp/duet-outcome --jobs 4
python3 -BS run.py /tmp/duet-outcome --jobs 4 --mode alt
python3 -BS analyze.py --data /tmp/duet-outcome --record
cmp data/panel.csv /tmp/duet-outcome/panel.csv
```
