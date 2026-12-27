# How did a usable comparison first appear?

This is a descriptive reanalysis of all 96 existing [acquisition origins](../memory/ACQUIRED.md), with outcomes already known. Freeze the tracing method before reconstructing these pedigrees. Use the original `acquire.csv` from `a7a187257d591c8829fec8c12234cebfe1d210c7`. No new seeds or conditions enter the study.

## Checks and definitions

Replay the donor's full 14,400 ticks and the ordinary intact 7,200-tick transfer. Use the unchanged two-unit memory simulator in single-tick calls. Those calls clear reporting flags, so track parenthood and net gains from food externally within each original window. Require exact agreement on all counters in the initial row, six donor windows and two ordinary transfer windows. For each newborn reconstruct both selected circuit chromosomes from the parents, child identifier and dedicated draw. Sum changed alleles and require equality to the simulator's mutation count in every tick. Use the original sampling draw to link fresh founders to donors and verify both chromosomes. Missing donors leave no sampled founders in this study.

Record two properties independently at every birth.

- **Delta** is the acquisition study's algebraic channel for the current minus the previous energy, up to sign and before clipping.
- **Motor** means a delta channel with unequal coefficients across actions. This permits an effect on score differences. It does not establish a behavioral change.

Classify the child by recomputing that same property on the two selected circuit chromosomes **before** mutation. The result is a statement about one actual pairing, with parental choices held fixed.

| Route | Present before mutation | Any parent expressed it | Changed circuit alleles |
|---|---|---|---|
| required_new | No | No | At least one |
| required_parent | No | Yes | At least one |
| assembled | Yes | No | None |
| sufficient | Yes | No | At least one |
| inherited | Yes | Yes | None |
| maintained | Yes | Yes | At least one |

Only the first two routes require mutation for that birth's observed property. In the fourth route the original pairing would have sufficed. Even the third route depends on earlier changes in the population. A chromosome passes as a whole before mutation, without crossing over inside the circuit. Report the first appearance and cumulative counts. Ties in completed tick use the lowest child identifier. Report full chromosomes for the lowest-index source illustrating each observed first motor route.

## Which appearances persisted?

Evaluate endpoints in the donor, the 256 sampled founders and the ordinary host. At each endpoint consider every live carrier of the relevant property. Trace each of its two physical circuit chromosomes independently through the actual copy selections. Never switch from one homolog to the other at a shared parent. A transfer preserves both strands. For each endpoint report the earliest qualifying appearance under three definitions.

1. **Any** follows a transmitted chromosome strand, allowing later mutations and gaps in expression.
2. **Continuous** additionally requires every intervening carrier on this strand to express the same property.
3. **Unchanged** further requires all 22 alleles on that chromosome to remain identical along the path.

Also count how many endpoint individuals trace at least one such strand to the population's very first carrier. The CSV stores the first carrier as root 0 and the three endpoint-specific roots as 1, 2 and 3. Tick 14,401 is the first possible recipient birth. Route counts accumulate through the endpoint. Zero tick and `absent` mark a missing event. Each 22-digit chromosome encodes the signed alleles by adding three to each value.

These are properties of diploid individuals on a physical transmission path. The other chromosome can change, and the receiving unit or the sign can change even during continuous expression. A transmitted strand can be a passenger. No path demonstrates that one mutation caused later establishment. Compare first versus retained appearances descriptively, show unsupported and extinct origins, and report conditional timings with denominators. No significance tests or selected reruns.
