# How much error in one reading can the two-link circuit tolerate?

[Main comparison](README.md) · [Calculation](impulse.py) · [Counts](impulses.json)

This exploratory check followed the large effect of replacing one
neutral reading by 36 or 60. For each of the 83 amplitude pairs
passing the main test, vary **one scalar** at a time by either sign
of each integer magnitude up to a stated radius. Preserve the target
of the original question. Require all 16 answers to stay uniquely
correct at every allowed location and magnitude.

| Radius | Eligible for changes anywhere | Pass anywhere | Eligible in waiting gap | Pass in waiting gap |
|---:|---:|---:|---:|---:|
| 1 | 82 | 28 | 83 | 45 |
| 2 | 81 | 10 | 83 | 28 |
| 3 | 79 | 0 | 83 | 8 |
| 4 | — | — | 83 | 2 |
| 5 | — | — | 83 | 0 |

All readings must stay positive. For a change anywhere this requires
d + radius ≤ 47. For changes confined to a waiting gap the original
scalar is always 48. We did not test radii above three across all
locations. The two gap-only cases at radius four have a=26 and
d=37 or 38. The original a=24, d=36 case is vulnerable to even a
one-unit change. Tolerating a change at any one location does not
imply tolerance to simultaneous changes or a new type of cue.

## Calculation

Let l be the number of updates **after** the changed reading. Put
u = (−1) to power l, j = floor(l/2). The change in final A for a unit
increase is u. For B it is l modulo 2. From the [recurrence](PROOF.md)
the change in Z is ju. Thus the changes in C,D are (1±j)u. For E,F
use zero at l=0. Otherwise the changes are −(2±floor((l−1)/2))u.

The original absolute state bound is 996. Through lag 15 a unit
change has absolute coefficient at most nine. Up to radius three
it therefore stays within 1,023. A waiting-gap change reaches lag
eight at most. Its coefficient is at most five, also safe through
radius five. Every disturbed suffix was independently stepped in
the [direct equations](../represent/circuit.py). The impulse formula
matched all six final values for every one of **206,352** perturbed
questions. This additional check used Python. The [native replay](run.py)
covers the registered grid and its controls.

## Exact boundary on these radii

Write r for the radius, k=8 and m=5 for changes anywhere, or k=5
and m=2 for a change in the waiting gap. Among eligible pairs all
answers survive exactly when

    2a − 48 ≥ r
    2(d − a) > kr
    240 − 6a − 2d ≥ mr

These came from the three vulnerable thresholds. At gap six with
the negative query, A must stay nonpositive when the current and
delayed pairs cancel. At gap seven with s=h=+1 and q=−1, C must
stay negative. Its distance from zero is 2(d−a) and its largest
unit coefficient is k. At that gap with s=+1 and h=q=−1, F must
stay nonpositive. Its distance is 240−6a−2d and its largest unit
coefficient is m. Equality is safe for A and F but unsafe for C.
The formulas were checked against both signs of every change at
every eligible amplitude pair and location. The passing sets were
nested over all tested radii.
