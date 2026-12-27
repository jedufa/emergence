# How two signs with different delays can inform one decision

The [longer forecast pilot](../longer.py) tested 96 treatment combinations on four source seeds. Three treatments survived both the final challenge and transplantation. Those three share just **two source seeds**. We deliberately examined the successful cases. They illustrate a mechanism and cannot estimate how often it evolves, whether simultaneous training is preferable, or whether four units outperform three.

In these examples a three-unit path **stores B, combines it with the next A, then delays that combined vote**. A fixed-state decision test separates the signal three ticks back from more recent B inputs. Removing one link abolishes almost the entire B effect while preserving a strong response to A. Some individuals implement the conjunction exactly. Others encode the same hidden vote but fail to use it consistently.

## What was replayed

These are separate from the [prospective A2/B1 experiment](../PLAN.md). Here A2 means the A sign encountered two updates before a decision and B3 means the B sign three updates before it. At full exposure gathering at a site is safe only when both past signs at that site were favorable. Agents receive a new pair each tick. They have no site matching service. A moving individual may carry signs from a different site.

All three selected treatments used simultaneous training, circuit mutation probability 4/1,024 per allele and gain 96. We reproduced all six source stages and three original transfer branches for each treatment. **All 27 rows matched** the pilot on all counters. Each source had 512 living donors. Each fresh recipient sampled 256 with replacement, transferring each donor's native policy, traits and circuit together. We checked every transferred allele, native founder positions, identifiers, initial energy and zero hidden state. The new transfers inherit their original recipient seeds, 10,000,000 above the corresponding source. They undergo 1,800 ticks with mutation disabled and sexual transmission intact.

| Case | Source | Units | Favorable raw A, B | Distinct sampled donors | Intact breeding children |
| --- | ---: | ---: | --- | ---: | ---: |
| I | 824002170 | 3 | −, + | 204 | 7,221 |
| II | 824002170 | 4 | −, + | 204 | 7,060 |
| III | 824004323 | 4 | +, − | 202 | 6,898 |

The three recipients ended at capacity with 512 agents. Replacing either sign stream with independent signs left zero survivors in all three cases. Moving the B forecast lead to two or four ticks while preserving the original food outcomes by time and site also left zero survivors. Counting breeding children in those mistimed branches gave 307 and 333 in I, 367 and 369 in II, and 442 and 394 in III.

## Decisions before recipient selection

We used every sampled founder. At each energy from 8 through 56 in steps of eight, we held every other native input fixed and tried all 256 four-tick histories of two signs, starting from empty hidden state. This gives 1,792 potential decisions per founder. For each B lag we flip only that B sign and hold A2 favorable. The A2 comparison holds B3 favorable. Effects are changes in gather probability in percentage points when the sign goes from unfavorable to favorable. Each history and energy receives equal weight.

| Case | A2 | B1 | B2 | B3 | B4 | Founders specific to both target lags |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| I | +31.28 | −0.11 | −2.37 | +29.01 | −0.82 | 105 |
| II | +43.29 | +4.81 | +2.45 | +43.13 | −1.31 | 146 |
| III | +48.25 | −5.66 | −7.20 | +48.24 | +0.01 | 167 |

The last column counts individuals whose positive A2 effect exceeds every absolute alternative A effect at lags 1, 3 and 4, and whose positive B3 effect exceeds every absolute alternative B effect at lags 1, 2 and 4. No comparisons between agents enter that definition.

For a stricter test, fix the other six history bits and change A2 and B3 in all four combinations. A group passes only if the individual gathers when both are favorable and withholds in all three other combinations. Out of 448 groups per founder, the average passing fractions were 28.22%, 39.12% and 46.25%. Respectively 59, 82 and 111 individuals passed a majority. All of these also met the two timing criteria above. With recurrent updates disabled, the A2 and B3 effects and joint passing fractions were exactly zero. The test measures potential choices at these native inputs. It does not estimate field decision frequencies.

## The path through the units

We removed each recurrent connection separately in both chromosome copies of all 256 founders and followed each resulting population. Each case had just two single-connection removals that led to extinction. We used those observations to identify the paths below, then examined how the three units actually responded. Unit indices start at zero.

| Case | Path | A2 effect after removing first link | B3 effect after removing first link | Breeding children after first or second link removal |
| --- | --- | ---: | ---: | ---: |
| I | 1 → 0 → 2 | +92.12 pp | within 0.01 pp of zero | 368 / 214 |
| II | 2 → 3 → 1 | +99.12 pp | −0.02 pp | 420 / 214 |
| III | 1 → 0 → 3 | +94.86 pp | +0.06 pp | 426 / 298 |

The stronger A effect after the first cut is consistent with the decision depending almost entirely on A. This is disastrous when both forecasts matter. Removing any one unit on each path also led to extinction. Removing the remaining unit in each four-unit case left 512 agents. This test removes its inputs, outputs and all incident recurrent weights. Other single-edge removals preserved a population for the observed period. That does not make the other weights irrelevant. The interventions affect all descendants and can change competition and mating.

## Checking arbitrarily long input histories

A short grid can miss dependence on earlier inputs. For each founder we constructed the full transition graph with 27 or 81 ternary states and four input pairs. We started from zero and followed all possible inputs until the reachable set stopped growing. From each reachable state we then tried all 64 three-pair suffixes. This covers every earlier input history of any length before the suffix. The proof concerns the given circuit in isolation, with the native decision inputs still fixed.

For exact hidden coding, the final hidden states attainable with two favorable signs must be disjoint from all final states attainable with one or both signs unfavorable. In every founder passing this test, the selected path also implemented a specific three-step rule up to internal sign conventions. The first unit holds B1. The next holds the sign of the sum of favorable-coded A1 and B2. The last holds the sign of the sum of favorable-coded A2 and B3. Mixed pairs give zero. In **none** of the founders could all four target sign pairs always be recovered separately from the hidden state. The shared operation preserves the distinction needed for safe gathering while compressing information.

| Case, 256 founders each | Exact hidden code | Exact action at ≥1 energy | Exact action at all 7 energies | Perfect on the four-tick grid alone |
| --- | ---: | ---: | ---: | ---: |
| I | 93 | 15 | 2 | 13 |
| II | 163 | 24 | 6 | 7 |
| III | 211 | 30 | 3 | 3 |

The exact action test requires gathering if and only if both target signs were favorable over the entire reachable-history check. Even a perfect code is insufficient to guarantee this. For example, 45, 17 and 9 exact-code founders respectively never passed a single four-way action group on the short grid. Earlier inputs can matter even for a founder that passed every short-grid group.

## An actual working circuit and two counterexamples

These examples were selected after the replay from case I. Use raw signs A and B, so favorable means A = −1 and B = +1. An update reads the previous states x, y and z simultaneously. Recipient UID 4 has these expressed weights.

- Next x equals sign(−2A + 2y).
- Next y equals sign(−A + 6B − 2y − 2z).
- Next z equals sign(2x).

The 6B term dominates the others even at their largest possible magnitudes, so y stores B exactly. At decision time z therefore equals sign(−A2 + B3). The network adds 96 × (−2x − 6z) to rest and 96 × (−2x) to gather. Subtracting cancels x and adds **576z** to the native gather-minus-rest margin. The native margin ranges from −358 to −178 over the tested energies. Only two favorable signs turn it positive. Checking all seven actions, gathering wins by at least 206 when both signs favor it and loses by at least 178 otherwise.

- **UID 1 has the hidden code but a different decision rule.** It gathers on every mixed-sign history in the four-tick probe. The favorable-favorable case is indistinguishable from these mixed cases if we observe only whether it gathered.
- **UID 26 passes every short-grid decision.** At energy 8, four consecutive favorable pairs from zero lead to hidden state (0, 1, 1) and gathering. Prepending just one more favorable pair leads to (1, 1, 0) and rest. The last four inputs, native state and correct response are unchanged.

## Reproduce

From this directory use a fresh output directory and the existing pilot CSV. The replay is serial. Only the three specified treatments can run. Python needs NumPy. The C++20 serial kernel needs a little-endian host and g++ with assertions enabled.

```bash
python3 replay.py /tmp/duet/longer.csv /tmp/duet/wiring
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 census.py /tmp/duet/wiring
python3 -m pytest -q -o addopts= test_census.py
```

Each case directory contains the full living donor census in `source.csv` and sampled chromosome pairs with donor identifiers in `copies.csv`. The two chromosome sequences each use A inputs, B inputs, recurrent matrix in receiving-unit row order, then action outputs in native action order. Add corresponding entries to obtain expressed coefficients. `native.csv` contains relative native scores and the action chosen in each possible hidden state. `transitions.csv` records all four native state transitions. Hidden-state indices use base three with unit 0 least significant and digits 0, 1 and 2 for states −1, 0 and +1. The independent Python reconstruction checks every native transition and action. `agents.csv` contains founder effects and closure tests. `counterexamples.csv` appears when a short-grid success fails on longer histories. `lesions.csv` and `branches.csv` report action probes and population outcomes. In `r01`, the first index is the receiver, so that lesion removes the connection from unit 1 to unit 0.
