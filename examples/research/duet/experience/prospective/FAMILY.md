# The first inherited switch was mostly about strength

The [assembly audit](ASSEMBLY.md) identified 835 probes where a
child's chosen combination responded to a recent gain and the other
three combinations and two complete parental controllers did not
show that switch. In the first chosen case **all six circuits already
computed the energy difference**. The inherited combination gave it
enough influence to change the decision.

## One unmutated pair

The [fixed selection](FAMILY_PLAN.md) picked origin 3670000003 at
index 0, the first qualifying pre-shock probe there. Agent 158578 was
born at step 50,783. It received strand 0 from 157757 and strand 1
from 158512. Both four-unit memory strands were unchanged. Native
loci were inherited under the ordinary rules.

At step 51,080, the agent was at site 161. Its six most recent balances
were 169, 173, 177, 181, 185 and 189. The last harvest had yielded five,
with a debit of one. Changing just 185 to 195 gives the same ending
balance after a hypothetical loss of five and that same debit.
At 185 the child gathered. At 195 only this combination switched to rest.

| Memory strands in the child's context | Response at birth | Action after gain | Action after loss |
| --- | ---: | --- | --- |
| 00 | 0 | Gather | Gather |
| 01, actual | +1 | Gather | Rest |
| 10 | 0 | Gather | Gather |
| 11 | 0 | Gather | Gather |
| First parent's pair | 0 | Gather | Gather |
| Second parent's pair | 0 | Gather | Gather |

Digits index the strand selected from each parent. Response at birth
is a signed count over six synthetic pairs. Both decision columns use
the same actual native context at 51,080. Each memory circuit was
reconstructed on the child's observation history. The counterfactual
balance was tested privately and never entered its actual history.

The transmitted strands differed at only one of 52 sites. The sole
difference was address 6, an output weight on unit 0. Unit 0 has no
input and cannot receive a link from an earlier unit. Its state stays
zero, so this difference has no effect on the controller. In this child
unit 1 negates the current energy and unit 2 combines its previous output
with the latest energy to compute **previous balance minus current
balance**. With either input pair, the sign of this comparison drives
the motor scores. The table shows the memory contribution alone.

| Input pair | Working vector, units 0 to 3 | Rest offset | Gather offset | Actual winning action in this test |
| --- | --- | ---: | ---: | --- |
| 185 → 189 | 0, −189, −4, 185 | −768 | +192 | Gather |
| 195 → 189 | 0, −189, +6, 175 | +384 | −576 | Rest |

The other five memory circuits also gave −4 and +6 on unit 2, but
their outputs did not reverse the native preference. The Python check
reads the four raw parental strands and independently recomputes all
twelve internal states and both displayed motor offsets for each.
Native action scoring still uses the W32 reference engine.

## Changing the actual birth

We also substituted each unmutated combination at the birth and let
the world continue. The chosen agent's actions were independently
recorded using a one-step reference kernel, with the full resulting
native row checked at each step. A zero in the first-difference field
on disk denotes the observed path.

| Draw | First action difference | Agent decisions | Direct children | Population at 72,000 |
| --- | ---: | ---: | ---: | ---: |
| 00 | 50,803 | 385 | 9 | 504 |
| 01, actual | — | 308 | 0 | 501 |
| 10 | 50,800 | 385 | 0 | 476 |
| 11 | 50,803 | 385 | 3 | 442 |

The alternative agents never reached the tested context at step 51,080.
All three were at site 130 then and rested, with balances 160, 137 and
168 respectively. All four worlds survived. This example demonstrates
how the chosen combination influenced a local decision. It supplies
no evidence of an advantage in reproduction or population persistence.

## Would a second copy of either strand suffice?

After seeing the similarity, we [specified a sensitivity check](DOSAGE_PLAN.md)
in this one origin. For each of its 47 probes across 22 agents where
all five original alternatives failed to show the switch, we also
tried two identical copies of either transmitted strand and one copy
of either with the other strand empty. The four additional tests use
the same observation history and native state.

* In 45 of 47 probes at least one doubled strand gave the switch.
* In 20 of 47 at least one single strand gave the switch. These counts
  overlap. For agent 158578 at 51,080 both doubled versions worked,
  while both single-strand versions failed.
* In two probes none of the four additional alternatives showed the
  switch in the encountered context. Only one of those two also had
  nonpositive newborn scores for all four extra alternatives.

That last observation was agent **192406**, step 61,625, site 717,
ending balance 6. The selected pairing combined three and four units.
The two strands differed at 19 shared sites. In the matched probe, all
ten circuits gathered after a gain. Only the actual combination rested
after the loss. This is one decision in one retrospectively examined
world. It cannot establish how common a dependence on different
strands is in the other 31 worlds. None of the 835 original probes should
automatically be labeled evidence of such a dependence.

## Reproduce

From the repository root with the panel and assembly files already
created. Each live command requires a new output file. Append `--read`
to check existing results without simulation.

```bash
p=examples/research/duet/experience/prospective
python3 -B "$p/family.py" panel.csv assembly.csv family.csv > outcomes.csv
python3 -B "$p/dosage.py" panel.csv assembly.csv dosage.csv
```

In family.csv the `strand` records give parent side, parent ID, copy,
width and all alleles in physical order. The `assay` records give
circuit index, sign, prior balance, ending balance, rest and gather
offsets, selected action and working state. The `choice` records
give draw, completed step, site, starting energy, action, intake
and remaining energy, with zero at death. The `window` records use
draw −1 for the common prefix.

In dosage.csv each `probe` gives completed step, agent, site, balance,
selected draw index, both strand lengths, mismatch count over shared
loci, four newborn scores, ten actions on gain and ten on loss.
The ten actions follow the six rows above, then two copies of the
first, two copies of the second, first alone and second alone. The
four extra newborn scores use that same final ordering.
