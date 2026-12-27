# The second native trait block cannot change a choice or a death

This is a correction to the interpretation of [LINKAGE.md](LINKAGE.md).
After seeing 67 origins, we noticed identical qualifying-birth counts
for split and bodies, and again for weights and mix. We inspected the
serial engine. Its 16 traits are stored, mutated, inherited and expressed.
Only **six** enter the active laws here.

| Trait | Function |
| ---: | --- |
| 0 | Sign determines mating compatibility |
| 1 | Movement cost, even for a blocked attempt |
| 2 | Amount gathered |
| 3 | Resistance to WDL damage |
| 4 | Resistance to jungle damage |
| 6 | Lifespan |

They are all in block 14. See movement_debit, apply_agent_effects and
choose_min_uid_mate in the [serial source](../../../../../engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu).
Changing segregation only in block 15 cannot affect these phenotypes.
Keep the entire original analysis and its correction factor. Treat
bodies versus split and mix versus weights as implementation checks.
Require identical measurements and probe decisions for both pairs,
apart from state and prefix hashes which also see inert genetic bytes.
They cannot independently corroborate a policy effect.

## Additional intervention

We have not run these new arms. Use the same 256 linkage origins and
no mutation. Every other condition including the opening and ordinary
mating stays fixed. Keep block 15 on its own address. Break linkage
inside block 14 by taking independent random homolog bits for traits
1, 2, 3, 4 and 6 at recombination addresses 16 + trait number, keyed
by the same tick, child and parents. Keep the original address 14 for
trait 0, so that its own transmission bit is unchanged on a matched
birth. Keep the two inert traits of that block on 14 as well. Use the
following new histories.

* **loose** repeats bodies with the new active trait rule. The policy
  stays on one intact homolog per parent.
* **both** repeats mix with the new active trait rule. The 14 policy
  blocks continue to use their ordinary addresses.

Verify the received allele per child, side and trait. On the original
eight control indices repeat both new histories with alternate
inheritance and mating implementations. Check the same initial
opportunity and the same ordinary-birth probes as before. In loose,
one intact policy pair must match at each decision.

Use the original two binary endpoints and six additional two-sided
paired sign tests, dropping ties and multiplying p by six. Predict
loose over bodies and both over mix for the active trait contrast and
both over loose for policy assortment while traits assort separately.
Require positive direction and adjusted p below 0.05 on both endpoints
for an advantage. Report opposite signs too. These are exploratory
follow-ups on reused seeds. Changing the association of active trait
alleles can change later survival, mating and selection in many ways.
No inference about equivalence follows from a null result.
