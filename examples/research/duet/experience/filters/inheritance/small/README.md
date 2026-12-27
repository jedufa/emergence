# How far can one or two steps reach?

**No exact match** appeared among 7,303,614 candidate edits across the
192 C−A carriers. Each candidate failed by the sixth mature history
in the fixed [screen](../SCREEN.md). Thus even on this small subset
of inputs, reproducing the seven score totals exactly would require
more than two unit steps at existing addresses. This excludes neither
useful approximate edits nor a sequence of changes over generations.
No survival outcome entered this calculation.

| Starting group | Carriers | One address, any other legal value | Two distinct addresses, one step each | Matches |
|---|---:|---:|---:|---:|
| C−A and B−A | 191 | 156,684 | 7,130,711 | 0 |
| C−A only | 1 | 552 | 15,667 | 0 |

## Scope and cross-checks

For seed 4082144908 at 57,600, [scan.py](scan.py) checks the source
digest, native census and exact hidden values of all 512 living agents.
[scan.cpp](scan.cpp) independently steps signed physical rows and
classifies output impulses. It checks the Python labels and hidden
states for every agent and all 25,536 target vectors, including repeated
histories. The target uses the original clipped recurrence, replacing A
by B at the gap output and reversing the companion where present. We
compare the summed contribution to every action, with gain 96.

One address means a homolog and a local base index. Each has six other
legal values. Singles include 51,509 one-step and 48,022 two-step edits.
Pairs include edits at the same local index on different homologs.
All pairs are unordered. For address degrees d (one legal direction
at ±3 and two elsewhere), the number of pairs within one strand is
((sum d)² − sum d²)/2. Between strands it is the product of the
strand totals. Python checks the enumeration by homolog, cost and
overlap. Rank, reverse and diagonal edge positions remain in the
denominator even when they have no effect. Candidates with identical
expression count separately.

The loop checks the 133 mature histories in listed order, with C varying
fastest. One discrepancy is sufficient for rejection. The sixth history
is (1,26,1,26,26,26), latest first. No probe sample can establish
universal equivalence. A single disagreement does establish failure.

[Classes](classes.csv) and [carriers](carriers.csv) give attempts and
matches. The error columns aggregate the sum of absolute discrepancies
over seven actions and the largest single discrepancy, **at the first
failure of each candidate only**. The final column is the longest
matching prefix in that row. [Matches](matches.csv) has a header only.

## Reproduce

From the repository root, set DATA to the evidence archive's extracted
data directory. Python 3.10+ and g++ with C++20 suffice. The default
run verifies all three tables byte for byte. Supply `--out NEW` for
a fresh output directory. A raw replayed source with the same digest
can replace the compressed input.

```bash
s=examples/research/duet/experience/filters/inheritance/small
python3 -BS "$s/scan.py" "$DATA/origin_link/forecast/snapshots/4082144908.source.z"
```
