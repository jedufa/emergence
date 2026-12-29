# One behavioral rule behind many different tables

[Original study](PLAN.md) · [Endpoint archive](pools.csv) · [Witnesses](lineage.json)
· [Secondary prediction for fresh pools](POLICY.md)

**In 24 of 128 pilot pools with mutation and interruptions, the endpoint
draw followed a rule absent from every cell at the start.** Gather one
preferred sign. Keep that preference through rests and interruptions.
Switch after gathering harmful food. It is the persistent competitor in
the [transfer study](TRANSFER.md), allowing either initial preference.
This comparison was chosen **after** examining the pilot results.

## Count the behavior, including early losses

Each matched arm had 128 assignments. Rebuilding the initial 32,768
cells found just one instance of either orientation, in pool 11.

| Conditions | Occupied at end | Draw follows rule | Rule absent from initial pool and drawn at end |
|---|---:|---:|---:|
| Uninterrupted, copied | 128 | 1 | 0 |
| Interrupted, copied | 34 | 1 | 0 |
| Uninterrupted, mutating | 128 | 5 | 5 |
| Interrupted, mutating | 32 | 25 | 24 |

The five and 25 positive draws came from disjoint sets of pools. This is the chance
of detecting the rule with one draw per assigned pool. It is sensitive
to extinction and cannot estimate all carriers or all prior occurrences.

The 28 interrupted mutating draws passing the 16-answer test contained
19 distinct table codes but only **five** distinct action policies.
Sixteen prefer negative first and nine prefer positive first under
the rule above. The three exceptional draws each have their own policy.

* Pool 6 can switch preference after resting on the other scent.
* Pool 66 can enter its second state but never return.
* Pool 90 never leaves its first state under its own actions. Its second
  state can be reached by imposing an energy gain while it rests.

The last example passes all 16 imposed answers despite acting exactly
like a fixed policy. Enumerating all 147,456 legal tables finds 800
passing the imposed test, including all 32 implementing the persistent
rule. Four transition bits per persistent table concern gains during
rests and can vary without changing a voluntary choice.

The [reader](lineage.py) checks all reachable pairs of states from birth.
It compares the two actions for every signed offer, good or bad, and
every blank. It follows the update using the agent's own action and
energy-rise bit. This proves equality of action sequences for all finite
offer histories in that model, including arbitrary blank runs. It does
not require equal internal codes. Some distinguishing sequences could
be impossible under a specific resource budget or timing protocol.
The comparison does not extend to imposed outcomes or new controller
inputs.

## What changed in the sampled lineages?

Of 32 occupied interrupted mutating pools, six sampled lines started
with a passing table. One never passed. Another 25 recorded a first
transition from failing to passing, between generations 1 and 24.
Independently rescoring the two stored tables verified one bit changed
in each case and that changing it back restores the original failure.
The endpoints passed in 22 of those 25. Seven of the 28 passing lines,
including lines with a passing founder, had lost and regained the
diagnostic response at least once.

**Nineteen of those 25 first edits restored retention on blanks.**
Fourteen set bit 14 to one, keeping state one on a blank. Five cleared
bit 8, keeping state zero. The remaining six changed transitions at
signed offers. Bits are numbered from zero. These are first diagnostic
crossings on the sampled line according to the stored parent and child
record. The archive cannot date the first occurrence of a closed-loop
policy anywhere in a population. It omits the intermediate genomes.

* Transferring the acquired allele directly to the sampled lineage's
  founder yielded 20 diagnostic passes, four failures and one unchanged
  allele. Only ten of the resulting tables implemented the persistent rule.
* Among the 21 persistent endpoints with a recorded crossing, restoring
  the earlier allele broke the persistent policy in every case. The
  reverted endpoint in pool 24 still passed the imposed test.
* The six passing draws from pools with **zero** diagnostic-positive
  founders were 12, 33, 37, 42, 102 and 111. Each first passed by
  setting bit 14. Restoring zero in each endpoint broke the test.
  Moving the allele to the original founder sufficed for four of six.
  The two exceptions were pools 33 and 111. The rest of the table
  mattered.

The interventions rescore detached tables. They do not rerun selection,
establish a fitness effect of an edit or measure its probability in W32.

## Reproduction

From the repository root, run the archived comparison and checks.
The tests compare regenerated founder cells against a separate C++
standard-library draw, inspect inactive bits and enumerate the legal
table space. The JSON uses gap then mutation as two binary digits for
each arm. A missing edge means the line started passing or never passed.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies
python3 -BS -m "$m.lineage"
python3 -BS -m unittest "$m.test_lineage"
```
