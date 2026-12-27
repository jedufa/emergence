# Did the transplanted circuits contain a subtraction?

**Yes. All 73 origins with a surviving donor supplied a majority of founders with an exact energy difference in the input to at least one hidden unit.** The 23 origins without donors supplied the ordinary blank circuit. Of 24,576 transplanted founders across all 96 starts, 17,810 (72.47%) had an opposed pair of input weights. In 6,027 (24.52%) at least one such unit guaranteed the sign of any nonzero change, directly or reversed, regardless of earlier hidden state.

This is a descriptive replay of the [two-reading experiment](../PAIR_PLAN.md). It inspects actual recipients **before their first decision**. It uses no new origins. All 576 stage records from the replay matched the complete original panel. The census includes both chromosome copies of all 256 founders per origin. Among the 18,688 founders with donor material, 14,533 distinct donor individuals were sampled across origins. Donors and repeated draws are nested inside each origin.

## Counts at recipient tick zero

| Unit property | Origins with any | Origins with majority | Founders with any | Individual units |
| --- | ---: | ---: | ---: | ---: |
| Opposed inputs | 73 | 73 | 17,810 | 21,436 |
| Opposed, with a nonzero output to any action | 73 | 73 | 17,810 | 21,425 |
| Opposed, direct to gather or rest | 73 | 73 | 17,729 | 20,737 |
| Opposed, unequal gather and rest weights | 73 | 73 | 17,702 | 20,446 |
| Opposed, gather relative to rest favors a gain | 73 | 73 | 17,677 | 20,062 |
| Opposed, gather relative to rest favors a loss | 57 | 0 | 382 | 384 |
| Exact for nonzero changes | 66 | 23 | 6,027 | 6,159 |
| Exact, unequal gather and rest weights | 65 | 23 | 5,968 | 6,060 |
| Exact, gather relative to rest favors a gain | 64 | 23 | 5,956 | 6,047 |
| Exact, gather relative to rest favors a loss | 8 | 0 | 13 | 13 |
| Exact including unchanged readings | 58 | 13 | 4,281 | 4,334 |

Among the 73 donor-bearing origins, the number of founders with an opposed input ranged from 227 to 254 (median 245). The number with a sign guarantee ranged from 0 to 245 (median 50). Of the 6,159 units with that guarantee, 2,211 produced a positive sign on a gain and 3,948 produced a negative sign. Either convention can favor gathering through the output weights.

All 73 donor-bearing intact populations survived, including seven with no founder carrying the stronger sign guarantee. This shows a guaranteed sign in an individual founder unit was unnecessary at transfer in those seven cases. Recurrence, other units, restricted ranges of actual changes and subsequent inheritance remain possible contributors. The absence of opposed inputs among the 23 blank transfers coincided with complete source loss. Their failure cannot isolate the effect of subtraction. The [paired interventions](../pair.cpp) address functional use separately.

## What qualifies as a comparator?

Use the **expressed** weight at each locus, the sum of the two inherited copies. For each of three hidden units let `a` multiply the earlier reading, `b` the later reading and `r` the three incoming recurrent weights. Let `h` be the old ternary hidden state. The updated unit is

```text
sign(a × (before − 32) + b × (after − 32) + r · h)
```

With nonzero `b` and `a = −b`, the sensory term equals `b × (after − before)`. We call this **opposed**. The shared centering constant cancels. An opposed input alone need not control the final hidden sign.

Let `R` be the sum of absolute incoming recurrent weights. A unit is **exact for nonzero changes** when it is opposed and `abs(b) > R`. Then even the smallest nonzero integer change dominates every possible recurrent term. A positive `b` gives the sign of the change, a negative one reverses it. Equality fails because an adversarial hidden state can force a tie. Unequal magnitudes fail the all-pairs test because at a sufficiently large shared level, reversing a unit change leaves the same sign. The observer separately checks the actual update on all 27 previous states with changes in both directions between 32 and 33 and between 32,766 and 32,767. These are mathematical boundary probes. The ecology need not reach every combination. Only opposed units with `R = 0` also guarantee zero on unchanged readings.

An **output** has some nonzero weight to one of seven actions. **Direct** means at least one nonzero weight to gather or rest. A **contrast** requires unequal weights to those two actions. A **gain** orientation means `b × (gather − rest) > 0`, so a rise favors gathering relative to rest in this unit's contribution when the sensory difference determines its sign. A **loss** orientation reverses that effect. Equal nonzero outputs to gather and rest cancel in their comparison. The other units and native policy still compete for the actual action. One founder may carry multiple units with different orientations.

## Reproduce the census

Use [the pair experiment](../PAIR_PLAN.md) at commit `a2e0428621602f3d5d6cf72afc692bbe3bc12b40` with these observer files. From this directory use Python with NumPy and g++ supporting C++20. Supply the original panel and choose a new output directory.

```bash
python3 -B observe.py "$HOME/w32-opposed" --check /path/to/pair.csv
python3 -B observe.py "$HOME/w32-opposed" --read --check /path/to/pair.csv
```

The first command reruns only the six source stages using the existing seeds and the original `centered_pair` inputs. The second rereads the census. The observer calls the ordinary whole-genome transplant and stops at recipient tick zero. It records both chromosome copies from every founder. A separate replay of the selection of donor slots checks their provenance. Hosts with no donor retain all 256 blank circuits. Duplicate donor draws count once per actual recipient founder. No survivor filter or new origins enter the census.

* `sources.csv` contains the six chronological source records per origin. The `--check` option validates the complete panel and compares the six records field by field.
* `founders.csv` contains recipient IDs, donor IDs (zero denotes fallback), a three-bit mask of exact units and both 36-locus copies in the simulation's order. Bit zero denotes unit zero.
* `origins.csv` contains per-origin counts of founders with at least one qualifying unit. Columns prefixed `units_` count each qualifying unit individually. The summary on standard output reports how many origins have any qualifying founder and how many have a strict majority (at least 129).

Only the four earlier development origins are used by `--development`. They are excluded from all counts above. The three algebra and provenance tests in [test_opposed.py](test_opposed.py) run without simulating worlds.

### Recorded SHA-256 digests

| File | SHA-256 |
| --- | --- |
| Original `pair.csv` | `5eab6c815b2d29883beffc516b6f688505ed813c6be3572e7aeae0967032fb95` |
| `sources.csv` | `f786c912eefa1397d37e16cd0173717bd2a037dcfd29cab0d5abb045c8a4fe5d` |
| `founders.csv` | `9b1bbd8a4b02c291b88c5a9a461e62929e58da8a2bcc9ad431bd6f686a52f257` |
| `origins.csv` | `d6527f7ba25574fb586a70a9329087b20f4f4a945f36b983d9c9510aa331666e` |
