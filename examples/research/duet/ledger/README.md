# How much reproduction can rest alone support?

**Every one of 1,280 rest-only worlds went extinct by transition 768.** Together they produced 379,482 children, of whom 208,196 went on to breed. The deepest observed ancestry spanned 85 parent-child links. Across 121,797,309 actions every agent rested and food intake was exactly zero.

Conserving energy at birth did not eliminate this burst. In fact, with the usual W32 founder reserves and a 30-unit eligibility threshold, balanced transfer produced more breeding children than the legacy rule on **all 64 paired seeds**. Rest refunds the base metabolic cost, both parents must rest to reproduce, and a new agent has a fresh health and age budget.

## Where the energy went

Both parents pay 30 per birth. The legacy child gets 80 and adds 20 to total living energy. The balanced child gets 60. The [ledger](ledger.cpp) verified the following identity after each of 573,202 nonempty transitions.

```text
living energy after = living energy before
                    + child credits − parent fees − energy carried by deaths
```

All-rest agents keep the same energy through the action phase. Each living parent must then have either paid exactly 30 for a recorded birth or retained its pre-step energy. Birth credits, parent identities and all survivor balances are checked individually. The cumulative identity over all worlds was 38,760,320 initial energy + 3,333,040 injected − 42,093,360 lost = 0.

A death and birth can use the same physical slot on one transition. The audit saves the old occupant's ID and energy before stepping. Of 707,162 deaths, 172,687 had their slots reused immediately. Those deaths removed 6,355,211 energy. Reading the replacement's energy would misstate the loss.

## The threshold changes what happens after a birth

With no intake, a child born with 60 can pay 30 twice when the minimum is 30. A parent paying the last 30 is still listed as alive at energy zero until the following transition. It can then free a slot for another birth without taking any energy out of the system. With a minimum of 31, the first payment leaves too little for a second. A child born with 80 can pay twice at either threshold and retain 20. It can continue occupying its site.

Under balanced transfer at minimum 30 with native reserves, an average of 1,372.5 distinct children paid twice and 1,146.8 slots of exhausted agents were reused immediately. Raising the minimum by one removed all second payments by children and lowered the number of breeding children on every seed. The same change in the legacy arm had mixed effects, with the lower setting yielding 34 wins, 30 losses and a mean difference of −2.2 breeding children.

### Native founder reserves

Each cell averages 64 matched worlds. Counts include the entire run until extinction. Breeders are distinct children that became parents. The injection column is the excess of total child credits over total parental payments.

| Minimum | Child credit | Births | Breeders | Net energy injected | Median extinction tick |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 80 | 709.6 | 378.2 | 14,192.5 | 595 |
| 30 | 60 | 1,863.2 | 1,437.1 | 0 | 633 |
| 31 | 80 | 709.9 | 380.4 | 14,197.2 | 596 |
| 31 | 60 | 364.0 | 182.4 | 0 | 499 |
| 60 | 80 | 311.1 | 154.2 | 6,221.9 | 478 |
| 60 | 60 | 311.1 | 154.2 | 0 | 478 |
| 61 | 80 | 310.0 | 154.1 | 6,200.9 | 477 |
| 61 | 60 | 186.8 | 0 | 0 | 392 |
| 100 | 80 | 139.0 | 0 | 2,779.1 | 389 |
| 100 | 60 | 139.0 | 0 | 0 | 389 |

At minimum 60 a child can reproduce once under either rule. At 100 no newborn qualifies without obtaining more energy. For both minima, birth, death, survival and breeding-child counts matched between credits on every seed and at every checkpoint, despite different energy balances. This is a useful diagnostic contrast.

### Equal 60-unit founder reserves

With a minimum of 30 the balanced arm averaged 189.7 breeding children, versus 141.8 for legacy. Balanced transfer won 52 pairs, tied one and lost 11. Despite that higher count the balanced populations died earlier on average by 32.3 ticks. At minimum 31 the means were 17.5 and 28.3 respectively. At minimum 60 both averaged 17.5. At minima 61 and 100 no founder had enough energy to make the first payment under the eligibility rule, so no child was born.

## Design and interpretation

The study uses W32's [native serial CPU implementation](../../../../engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu), ordinary site updates and 256 scattered founders. The two gather intercept alleles are set to −22, the [blank −48 policy](../bias/README.md), with no learned network and no mutation. All other policy settings and traits use the [study initialization](../../w32_study.hpp). The resistance and lifespan loci are zero, so an individual can act for at most 385 ticks. Food stays in the environment. The policy never chooses to take it.

Use seeds 950000017 + 2111i for i from 0 through 63. Repeat each seed under all 20 combinations of native or uniform founder energy, minimum eligibility 30, 31, 60, 61 or 100 and child credits 60 or 80. Native founders have 160 through 191 energy by slot, except slots 2 and 3 with 300, for 45,203 total. Equalizing at 60 reduces total starting energy to 15,360. This intervention changes both the level and the spread of reserves.

All 1,280 worlds were still alive at checkpoint 200. Only 243 were alive at 512, and none at 1,024, 1,800 or 3,600. For example, with native founders, minimum 30 and balanced transfer, mean population was 489.9 at 200 with 26,577 energy remaining. By 512 there were just 13.7 living agents and 773 energy on average. No child was born at or after 1,024 in any arm. This is an inert control. It does not measure adaptation or establish how a feeding population would respond to a threshold change. For feeding tests, report intake, survival and births producing new parents late in the run alongside cumulative reproduction.

## Reproduction and output

From the repository root, use g++ with C++20 and Python's standard library. The optional tests use pytest. Choose a new output directory. Default concurrency is two CPU workers.

```bash
P=examples/research/duet/ledger
OUT="$HOME/w32-rest-ledger"
python3 "$P/run.py" "$OUT"
python3 "$P/analyze.py" "$OUT/ledger.csv" > "$OUT/summary.csv"
python3 "$P/analyze.py" "$OUT/ledger.csv" --contrasts > "$OUT/contrasts.csv"
python3 -m pytest -q "$P/test_ledger.py"
```

The raw CSV contains 6,400 rows, one per world and checkpoint. SHA-256 for the recorded ledger is `bc500f825ff64d9da4183a7d7cc113594e55a85bda7036ecf60ab79d2d6d4338`.

* `ticks` counts transitions actually advanced. After extinction the remaining checkpoints carry forward cumulative totals and zero living energy. `zero_alive` counts occupants awaiting removal.
* `founder_payments` counts founder contributions, one per parent per birth. A nonfounder can pay at most twice. Thus founder payments plus breeders plus `twice` must equal twice the birth count. `depth` records the maximum ancestral path length ever observed.
* `window_births` and `window_breeders` count only children born since the previous checkpoint and, for the latter, breeding by this checkpoint. The corresponding `late_` counters start at tick 1,024.
* `exhausted`, `aged` and `health_loss` partition death counts in that priority order if several conditions coincide. `lost` is energy removed from the living population. `reuse_loss` is the part attributable to same-transition reuse.
* Summary counts are arithmetic means by condition unless marked as survival, capacity, last extinction or median observation time. Contrasts subtract B from A within each seed. The design is diagnostic and the differences are descriptive.
