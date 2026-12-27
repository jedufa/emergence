# One inherited row could change the fate of a replay

The [main panel](../README.md) asked about average direction across
founders. Here we selected every food field where Whole and Rows
ended on opposite sides of extinction. We isolated one transmission
per disagreement. We could reproduce the change on the original
history. **None of these selected effects passed the planned test on
new food after the consequential birth.**

## What a pair means

[Cutoffs](PLAN.md) count proposed donor switches, including identical
packets. With no switches the endpoint had to match Whole. Allowing
the exact total in the Rows history had to match Rows. We repeatedly
kept two tested counts with opposite survival until they were adjacent.
This need not find a unique transition or the first such transition.

At the isolated birth, High allowed just one more transfer than Low.
All later extra strands were transmitted intact on both branches.
The [frame check](study.py) confined the entire state difference after
that birth step to one physical packet of one newborn. Resuming from
those states on the discovery field reproduced the endpoint hashes.
We then varied only the food key from the following step for 16 new
paired continuations. All runs ended by 72,000.

## Discovery outcomes and new fields

| Founder | Food field | High cutoff | Low → High agents on discovery field | Low only | High only | Both | Neither | Two-sided p |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 3860460236 | [3941358952](data/3860460236_3941358952.json) | 1,926 | 405 → 0 | 4 | 4 | 7 | 1 | 1 |
| 3863005896 | [3863005896](data/3863005896_3863005896.json) | 125 | 512 → 0 | 1 | 3 | 10 | 2 | 0.625 |
| 3864435382 | [3944406690](data/3864435382_3944406690.json) | 503 | 0 → 404 | 3 | 0 | 1 | 12 | 0.25 |
| 3864435382 | [3944408569](data/3864435382_3944408569.json) | 191 | 435 → 0 | 1 | 1 | 0 | 14 | 1 |
| 3867362891 | [3946653974](data/3867362891_3946653974.json) | 105 | 0 → 409 | 0 | 1 | 0 | 15 | 1 |

The p values compare **only** the two discordant columns on the new
fields within a single transition. Every [adjusted p](reports/tests.csv)
is 1 after multiplying by five and capping at 1. Four of the five
cases had too few discordant pairs to pass even if all those pairs had
favored the same side. The remaining case split four to four. These
results leave considerable uncertainty about conditional effects.
The cases come from four founders, and two inherited from the same
parent. They provide no estimate of the prevalence of consequential
rows in a random birth.

## Who made the first different choice?

[Every substitution](dissect/reports/effects.csv) holds the native
decision context and the agent's own earlier balances fixed. We
replaced each subset of the expressed coefficients that differed
between Low and High and recomputed the hidden state. A subset could
have produced a different earlier history had it actually been
inherited.

* In four cases the newborn itself first differed, always from rest
  to gather. In three a single motor change was sufficient. The
  remaining case needed both a sensor and a gather weight. They had
  appeared 760 steps apart on the incoming ancestral path. The
  [worked examples](EXAMPLES.md) show that timeline and the two
  opposite outcomes from a single parent's identical packet switch.
* The fifth case first appeared in the **next generation**. At step
  57,619 newborn 161301 received the changed row. At 57,660 this
  agent became a parent of 161374. The [parent check](parents.csv)
  matched the entire inherited strand on each side of the comparison.
  At 57,662 the offspring first chose gather in place of moving east.
  Either a sensor change or a motor change alone reproduced the high
  action. This agent had just one past reading of 22, so the change
  cannot establish a need for multiple older observations.

[Ancestral paths](ancestry/reports/paths.csv) · [Retained values and
signs](ancestry/reports/changes.csv) · [Physical and expressed
differences](reports/changes.csv) · [Comparison on other recorded
histories](histories/README.md)

## Reproduction

The [main replay guide](../REPLAY.md) regenerates the source frames
and cutoff histories. The [follow-up guide](PROCEDURE.md) covers
ancestry and first choices. We added an explicit parent-ID check
after seeing a different first actor. With the source snapshots,
run the following from the repository root.

```bash
p=examples/research/duet/experience/linkage/pivot
python3 -BS "$p/pedigree.py" "$frames"
```

The [check](pedigree.py) reproduces the matched records, reads both
native parent IDs, reconstructs the gamete choice for a direct
offspring and verifies all physical memory values on the received
strand. Two executions of the first ancestry case at different CPU
priorities gave byte-identical lineages. This technical repeat adds
no new founder.
