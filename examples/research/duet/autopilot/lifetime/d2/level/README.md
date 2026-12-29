# A fixed six-row circuit answers all 16 repeated-level questions

[Plan](PLAN.md) · [Earlier search](../search/README.md) ·
[Method and equations](MECHANISM.md) · [Exact weights and results](results.json)

**This synthetic circuit solved the repeated-level test at both gaps.**
Exchanging one private value between two outcome histories reversed
every answer. The solution is extremely sensitive to timing and
magnitude. Of the 41 gaps from zero to 40, it passed all eight
questions only at the two gaps used to design it.

The [earlier methods](../search/README.md) did not find a level
solution in 6,291,456 presentations. This separate construction
looked for compatible combinations of rows. It used the correct
answers to choose the connections and votes. Its search units differ
from full circuits and the counts cannot be used to compare speeds.

## Which experience matters?

Show two low readings (24,24) and two high readings (72,72), in either
order. Immediately after each pair supply 84 or 12, once each.
Separate the exposures by a neutral 48. Wait for six or seven more
48s. In two separate copies ask about each pair. A correct answer
gathers for the pair followed by 84 and rests for the other. The
actual reader receives only successive positive numbers.

The table shows gather scores divided by 96. Rest scores have the
opposite sign. The five other scores and the fixed ordinary policy
contribution are zero. Every reported decision is a unique maximum.

| First pair | First consequence | Gap 6, ask 24 | Gap 6, ask 72 | Gap 7, ask 24 | Gap 7, ask 72 |
|---|---:|---:|---:|---:|---:|
| 24,24 | 84 | +1 | −3 | +1 | −3 |
| 24,24 | 12 | −2 | +1 | −1 | +1 |
| 72,72 | 84 | −2 | +1 | −1 | +1 |
| 72,72 | 12 | +1 | −3 | +1 | −1 |

In an exploratory check, take the state after the first two neutral
updates following the last consequence. Swap row D with its counterpart
from the opposite consequence order while keeping cue order and all
later readings fixed. **All 16 motor scores for gather matched the
complete state swap** and every choice reversed. Swapping E alone
preserved all scores. A, B and C coincide there. F has no outgoing
connections. This identifies D at that time as sufficient for the
observed change. Other rows still participate in acquiring and using
the value.

## Where the answer breaks

| Change | Unique correct at gap 6 | Unique correct at gap 7 |
|---|---:|---:|
| Unchanged or sham copy | 8 | 8 |
| Clear private state before query | 4 | 4 |
| Disable all diagonal links from the start | 4 | 4 |
| Use ordered cues | 4 | 4 |
| Levels 25/71 | 7 | 6 |
| Levels 23/73 | 7 | 6 |
| Levels 30/66 | 6 | 5 |
| Consequences 13/83 | 7 | 7 |
| Consequences 11/85 | 7 | 6 |
| Consequences 18/78 | 7 | 7 |

Changing one amplitude by a single unit broke the perfect score in
both directions. The [row analysis](MECHANISM.md) shows that some
decisions require an internal value of exactly zero.

This is a fixed controller chosen for an imposed sequence. No hidden
target, query index, switch flag or clock entered the rows. The
consequences were independent of actions. Passing can exploit the
balanced format and the delay. It demonstrates neither spontaneous
evolution nor general learning. It leaves the [immediate scent
limitation](../../reference/README.md) intact. A living individual
on that route can update from energy only after acting. Here each
question itself updates the private state before the readout.

## Reproduce

From repository root, run

```sh
p=examples.research.duet.autopilot.lifetime.d2.level
python3 -BS -m unittest "$p.test_level"
python3 -BS -m "$p.run" --search --native
```

[The verifier](run.py) recomputes 12,832 updates in 704 detached
segments. The independent physical strand decoder and both native
scalar builds agreed on every state, score and action. The search
also reproduces the first hit and exact counters. Omitting both flags
checks just the Python calculations, controls and saved receipt.
No population is created.
