# An exploratory bound for the first 38 origins

29 December 2026 · [Duration study](../PLAN.md) · [Earlier reuse argument](../../exchange/POOLED.md) ·
[Bounds](results.json)

**Under the development reuse assumption, ordinary copy gained
29,534 to 56,860 challenge ticks over reading substitution in the
38-origin pilot.** This post hoc calculation leaves the registered
results unchanged. This calculation alone leaves pilot durations open. The [later panel](SUPPLEMENT.md) identifies the fresh-sign difference. The first
38 positions are part of the same 792-origin schedule.

| Growth | First 38 from survival margins | First 38 with reuse bound | Next 754 with reuse bound |
|---|---:|---:|---:|
| Blank | −86,394 to 100,793 | −62,551 to 91,349 | 34,999 to 188,899 |
| Copy | −57,596 to 100,793 | 29,534 to 56,860 | 257,510 to 284,836 |
| Fresh | −100,793 to 100,793 | −100,793 to 76,950 | 50,777 to 228,520 |

Each number is a bound on total ordinary minus substituted challenge
ticks across assigned origins. The next 754 have positive lower bounds
even without the reuse assumption. Subtract the pilot's upper and
lower bounds from the measured 792 total in reverse order. Among
entrants that died in both versions, every interval in either subgroup
still includes zero. A population duration advantage cannot establish
learning by an individual.

## Extra assumption

The [scheduler](../../../cuda/sprint/prefix.cuh) can reuse development
within a seed, mode and prefix. The [runner](../../../cuda/stream/runner.cu)
advances each challenge separately. Assume this accounting applies to
the saved panels. If one growth mode occurs k times with development
sum D, its contribution to logical minus physical ticks is at most
(k − 1)D. Batch splits can reduce savings. Never assume equality.

## Calculation

Each arm includes its mode's development and a challenge sum. Seven
origins per mode enter. Every entrant takes at least one challenge
tick and each survivor requires 14,399 more. In the [reading panel](../../data/reading.json)
the copy, substituted copy and withdrawal arms save 867,994 ticks.
Copy development must therefore be at least 433,997. Subtract three
times that from 1,402,069 logical ticks. At most 100,078 remain for
the three challenges whose respective minima are 43,204, 7 and 43,204.
Allocating the entire remaining 13,663 to either side gives the copy
bounds.

For blank and fresh, let B, C and F denote development sums. Let I
and O denote the [intersection](../../data/intersection.json) and
[overlap](../../data/overlap.json) logical totals. Their difference
J contains four copy arms. The four challenge minima imply
C ≤ 438,283. Seven entrants and 31 early losses require F ≥ 403,231.
If R is the reading total, J − R contains two copy arms with at least
43,204 challenge ticks each, minus the ordinary copy arm T including
its development. Thus T ≥ 2C + 86,408 − (J − R).

Overlap savings S = 3,037,563 obey S ≤ 2B + 4C + F. Combining the
inequalities gives

$$
3B + 2F + T \ge (3S + F)/2 - 4C + 86{,}408 - (J - R)
\ge 2{,}610{,}553.
$$

After subtracting this floor from I and allowing for the five
remaining challenge minima, at most 76,950 extra ticks remain. Both
blank arms share this allowance. Only ordinary fresh appears in I,
so substituted fresh retains its full horizon limit.

## Check

The tests supply aggregate arithmetic examples at all six pilot
endpoints, checking the four logical sums, challenge limits, reuse
inequalities and residual work. They also show that ignoring the
physical savings permits a negative copy contrast. These examples
are feasibility checks only. They do not reconstruct individual
durations or claim that a particular schedule realizes an endpoint.

```sh
m=examples.research.duet.experience.erg_memory.d2.pilot
python3 -BS -m "$m.run"
python3 -BS -m unittest "$m.test_pilot"
```
