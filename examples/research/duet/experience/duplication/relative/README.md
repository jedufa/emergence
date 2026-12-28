# A live template can change behavior, with an uncertain survival advantage

**10 of 256 populations survived with a live reference and split action
weights, compared with two after a physical copy.** No comparison
passed the planned correction. The contrast is worth replicating and
does not justify changing the engine default.

Each founder key supplied four CPU histories, all starting with 256
random policies and no extra memory. All four used the same six-row
limit, opening, growth opportunities, individual energy sensor and
fee schedule. For a new last row, the first two rules physically write
the donor's active input positions, with their original or random
signs. In the last two rules, the new row retains a reference to the
earlier row on that strand. Its input follows the expressed template
in later offspring, including the influence of a new mate, plus
ordinary mutable deviations. In transfer, each action coefficient
can also be split between the source and its copy. Initially the
copies calculate the same value and the split conserves the vote.
The [protocol](PROTOCOL.md) records the exact order and rules.

## Paired observations

| Result | Copy | Random signs | Template | Transfer |
| --- | ---: | ---: | ---: | ---: |
| Alive at tick 2,400 | 75 | 75 | 75 | 75 |
| Alive at 4,800 and at 57,600 | 60 | 60 | 61 | 61 |
| Origins changing a late paired choice | 39 | 44 | 50 | 54 |
| Mean fraction of late probes changing winner | 0.351% | 0.836% | 1.720% | 1.989% |
| Alive after the high-risk challenge | 2 | 4 | 8 | 10 |
| Alive with third balance replaced by second | 0 | 0 | 1 | 0 |

All rates average paired founder summaries, assigning zero to an
unobserved late interval. The paired probes vary a past balance
consistent with an opposing harvest while holding the current decision
state fixed. They measure discrimination in sampled contexts.
They need not be whole-world histories. Every population entering the
challenge had late probes. Terminal survival can reflect many other
aspects of the population.

Against physical copy, transfer won 40 and lost 22 response comparisons
(adjusted p = 0.180) and won 10 and lost two survival comparisons
(adjusted p = 0.231). Against template alone the corresponding splits
were 36/21 and 9/7. Against random signs they were 37/26 and 8/2.
[All six tests](data/tests.csv) are two-sided exact sign tests with
Bonferroni correction.

## What does the intervention reveal?

* Turning off just the split on the same recorded inputs changed
  2,019,098 of 92,057,368 sampled choices in 65 histories. These
  observations share ancestors. The unit of inference is the founder.
* Withdrawing the split at the challenge start while retaining
  references gave ten survivors. Nine matched the ordinary survivors,
  one was lost and one was gained. This is compatible with effects
  during evolution, substantial redundancy or both. The endpoint
  does not support a universal continuing requirement for the split.
* In the physical copy arm, 1,247 of 30,720 agents at the fork
  (4.06%) were at the six-row ceiling. In transfer it was 2,675 of
  31,213 (8.57%). No fork was entirely at the ceiling. This census
  cannot establish what an expanded controller would achieve.
* Growth failed to address a separate early bottleneck. More than
  two thirds of the assigned populations had already disappeared at
  the first observation. Comparisons restricted to survivors would
  discard most assignments.

## Verification and reproduction

[All 1,024 records](data/panel.csv) account for **15,619,020** executed
world ticks, excluding control checks and repeat builds. Paired
founders are the same in the sensory and recurrence extensions, so
those extensions do not increase the number of independent starts.
Both archived controls matched all five digests. Twenty alternate
runs matched the main build in every recorded field. The stress
fixture covers all 49 strand-width pairs, nested and conflicting
references, withdrawals and neutral appends. The two control CSVs
reuse the withdraw columns for the historical marker-removal check
only. A blank withdraw digest in the study panel means unassigned.
Reference hashes cover living agents at entry and branch endpoints,
separately from ordinary snapshot bytes. The earlier prefix hash
does not include references.

From this directory, the first command verifies the stored results.
The remaining commands rerun checks and simulations in a new folder.

```bash
python3 -BS analyze.py
python3 -BS stress.py
python3 -BS run.py /tmp/duet-relative --jobs 4
python3 -BS run.py /tmp/duet-relative --mode alt --jobs 4
python3 -BS analyze.py --data /tmp/duet-relative --record
cmp data/panel.csv /tmp/duet-relative/panel.csv
```
