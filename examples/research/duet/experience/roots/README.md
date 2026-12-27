# How one population acquired a balance comparison

A retrospective trace of [bias](../bias/PLAN.md) origin 330, seed
3310814471. This world was selected because it survived. It began with
the native W32 row, including founders' larger reserves. The experiment
scaled the constant feature from 32 to 1, provided the ending balance
sensor and allowed growth from zero additional loci. Times below count
**completed ticks**. The kernel's zero-based tick is one less.

## The family that made it through

The first newborns, 257 and 258, appeared at time 1. Agent 258 acquired
the first blank unit and never reproduced. All 420 agents alive at 72,000
trace back to just **two of the 256 founders**, 36 and 37. Their child
264, born at 12 with no extra units, was the first nonfounder to reproduce.

Agent 264 had a native rest bias of 50 and a gather bias of −1. Its
inherited tick-parity weights were −1 and +1 respectively. At time 28
these contributed −16 and +16 to scores of 40 and 47. Without those
two terms the scores would be 56 and 31. This supplied clock mattered
before additional memory was available. From 17 through 29 the agent
alternated rest and gather. Starting at 30, nine harvests of 5 less nine
maintenance units and one attack cost brought it to 65. Rest cost zero.

At 29 it mated with **its own parent 37**, paid 15 and retained 50.
Child 269 left no descendants alive at the end. A later child of the
same pair, 317, born at 81, is the sole second-generation ancestor in
the terminal pedigree. Agents 264 and 317 then had children together.
The mating rule permits close relatives. This severe bottleneck matters
when interpreting the spread of an allele.

## Growth, loss and retention

The first birth with any sensor-to-motor path was at 1,573. The first
structural depth of two appeared at 6,055. The first sampled gather switch
under the matched gain/loss probe came at 21,383 in agent 63704. It had
descendants at the end, but neither extra chromosome retained a row
there. Several routes to history sensitivity were possible.

For a concrete late decision, choose the latest audited, profitable
gather in the last hard window following a matched gain that switches
under the opposite reading. Require full-width history, the same agent
alive at the end and break ties by lowest UID. This selects **213309**.
Its two whole-copy paths share 418 transmissions before diverging. The
paths include empty copies that carried no extra genetic information.

| Time | UID | Event on the shared path |
| ---: | ---: | --- |
| 10,726 | 28350 | First blank row on this path |
| 12,104 | 32934 | Lost the row and returned to zero |
| 23,594 | 71029 | First row retained continuously to the end |
| 31,546 | 97219 | Added a fifth row, also retained |
| 32,618 | 100689 | Address 10 changed from 0 to +1, sensing on unit 1 |
| 40,348 | 125740 | Address 52 changed from 0 to +1, sensing on unit 4 |
| 49,926 | 155667 | Address 63 changed from 0 to −1, linking unit 1 into unit 4 |

That last edit was the only change on the transmitted six-unit copy.
The other copy had four units and lacked that address. In the expressed
circuit unit 1 copied the balance and unit 4 subtracted the previous
value of unit 1. Unit numbers start at zero. This comparison arose
before the risk increase at 57,600. Other genes and the native policy
also affected the choice.

## Remove just the link and restore it

At time 71,999 agent 213309 had balances 55, 59, 63, 67, 71, 75. A gain of
5 less maintenance took 71 to 75. To represent losing 5 instead, substitute
81 for 71 alone. In this context only unit 4 changes sign, from +4 to −6.
It contributes weights −6 to rest and +6 to gather with a sign gain of 96.

| Private replay | Rest score | Gather score | Winner of seven |
| --- | ---: | ---: | --- |
| Intact, gain | 1,158 | 1,623 | Gather |
| Intact, loss | 2,310 | 471 | Rest |
| Link removed, either reading | 1,158 | 1,431 | Gather |

The actual gather took 3 and left 77. We separately rescored **every
eligible matched context** in three retrospectively chosen lives. Clear
address 63 on each copy where it exists, rebuild state from the same
inputs, then restore the alleles and rebuild again. Native features and
action key are fixed. No alternative enters the world.

| UID | Eligible | Gather after gain only | Link removed | Restored |
| ---: | ---: | ---: | ---: | ---: |
| 155667, original edit | 12 | 9 | 0 | 9 |
| 155812, later carrier | 5 | 4 | 0 | 4 |
| 213309, final example | 61 | 61 | 0 | 61 |

The first link-dependent switch in 155667 was at 49,929, its third
decision. The first such switch on this path in the study's original
every-19-tick sample was at 50,054 in 155812. This isolates a cause of
the **decision contrast** in these contexts. The synthetic earlier
balance need not correspond to a possible full life. The [population experiment](../edge63/PLAN.md) separately prevents
the original mutation before the child makes its first decision.

At the end, 793 of 840 copies retained the address from 155667. Of those,
792 across 415 agents maintained a negative value throughout. In 391 of
420 living agents the same sufficient wiring for comparing two ordinary
in-range balances was present with a positive gather-over-rest weight
difference. Wiring alone cannot establish that the comparison decided
their actions. Shared ancestry can also spread a trait through drift.

## Reproduce

Use Python 3.10+ and g++ with C++20. Allow about 20 MB of disk in a new
directory. The default checks the original counter fingerprint. Optionally
add `--archive /path/to/bias.csv` for direct comparison.

```sh
d=examples/research/duet/experience/roots
python3 -B "$d/test_roots.py"
python3 -B "$d/trace.py" /tmp/w32-roots
python3 -B "$d/trace.py" /tmp/w32-roots --check
```

[record.cpp](record.cpp) reproduces the intact path and reconstructs
private rows for decisions. All 28 windows match the original measurement
rows, including every matched-probe count. [trace.py](trace.py) checks
the complete pedigree, replays both homolog paths and independently
recalculates the 468 private scores from recorded inputs and alleles.

Start with `summary.json` and `choice.json`. Inspect `early.csv` and
`native.csv` for the first 160 ticks, `lives.csv` and `terminal.csv` for
ancestry and the census, `copies.csv` and `transmissions.csv` for mutation
paths, `switches.csv` for sampled gather switches, and `link.csv` for the
three-agent replay. In the latter, modes 0, 1 and 2 mean intact, removed
and restored. Sign +1 denotes gain. In the sampled switch log a zero
intake with `same_uid=0` means unobserved.
