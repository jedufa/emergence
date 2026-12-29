# Two legal link changes broaden the range of usable signals

[Plan](PLAN.md) · [Earlier controller](../represent/README.md) ·
[Sign proof](PROOF.md) · [Aggregates](results.json) · [One changed reading](IMPULSE.md)

**Both new links together let the designed six rows answer all
16 questions at 83 amplitude pairs, including all 78 predicted pairs.**
The earlier design passed 49. The change gained 60 and lost 26.
One link on its own left the entire passing set unchanged. The other
on its own lost those 26 and gained none.

## What was held fixed?

Start from the [existing ordered example](../represent/DESIGN.md).
At each update, row E used to take the previous C, and F the previous
D. Add the previous A to each. In the first strand these are point
edits from zero to +1 at zero-based addresses 61 and 79. All other
links, votes, diagonal connections, initial values, ordinary scores
and timing are unchanged. Neither proposed weight changes during a
lifetime. No new sensor, state slot or mutation operator is required.

For each positive integer a and d from 1 to 47, show two cues,
(48−a, 48+a) and its reverse. One is followed by 48+d, the other by
48−d. A neutral 48 separates the exposures. Cross both cue orders,
both outcome orders and both questions after six or seven additional
neutral readings. A pass requires gather for the cue that preceded
the higher outcome and rest for the other, with unique winners
on all eight questions at both gaps. The same starting weights apply
across the entire grid for each design.

| Added links | Pass gap 6 | Pass gap 7 | Pass both | Of 78 predicted | Gained | Lost |
|---|---:|---:|---:|---:|---:|---:|
| Neither | 49 | 696 | 49 | 21 | 0 | 0 |
| A to E | 49 | 696 | 49 | 21 | 0 | 0 |
| A to F | 49 | 528 | 23 | 21 | 0 | 26 |
| Both | 193 | 528 | 83 | 78 | 60 | 26 |

The first link can be neutral under this exact pass criterion and
yet matter strongly after the second. Neutrality here refers only
to the set passing both gaps. It says nothing about identical scores,
all physical states, reproductive success or mutation frequency.

## Exactly which signals worked?

The [derived criterion](PROOF.md) for the two-link version is
**24 ≤ a < d and 3a + d ≤ 120** on this grid. The original prediction
used a strict final inequality. Five more pairs at equality passed.

| Cue amplitude a | Consequence amplitudes d passing both gaps |
|---:|---:|
| 24 | 25–47 |
| 25 | 26–45 |
| 26 | 27–42 |
| 27 | 28–39 |
| 28 | 29–36 |
| 29 | 30–33 |

With the original ordered cues, both 12/84 and 13/83 consequences
now give 8/8 at each gap. Clearing state before the question or
disabling the diagonal throughout gives 4/8. Sham copying gives 8/8.
Repeated-level cues give 4/8. These apply at both gaps for each
feedback pair.

## The quiet interval still matters

Replace just one waiting reading of 48 by 36 or 60, in turn at
each position. This gives 12 versions of the six-step wait and
14 versions of the seven-step wait. With 12/84 outcomes only **3
of 26** versions retained 8/8. With 13/83 outcomes **none** did.
The others scored six or seven. Every count by position appears in
the [aggregate](results.json). A [separate check](IMPULSE.md) finds
smaller perturbations that some other amplitudes can tolerate.

These are deliberately imposed examples. They preserve the ordered
cue format and a deterministic offset. The amplitude grid measures
a property of this particular circuit. It does not show generalization
to another task, a way to receive current scent at the same choice,
a natural source of these readings, an evolved response or a lifetime
synaptic change.

## Reproduce

From the repository root, use standard Python and a C++20 compiler.

```sh
p=examples.research.duet.autopilot.lifetime.d2.robust
python3 -BS -m unittest "$p.test_robust"
python3 -BS -m "$p.run" --native
python3 -BS -m "$p.impulse" --replay
```

[The verifier](run.py) checked 141,376 grid questions and 576 controls
in both [detached native builds](../../reversal/actor.cpp). Each
final state, score and action matched the calculation. The two
complete output streams matched by digest over 2,199,408 scalar
updates each. Batches cover one cue amplitude at a time. No raw
trace is stored. Without `--native` the first replay checks only the
formula and the Python controls. No population is generated.
