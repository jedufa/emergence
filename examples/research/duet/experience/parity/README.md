# Does the fee adjustment change who reproduces?

**No differences in the serial replay.** For the four earlier eligibility origins we tested both original source cutoffs (32 and 40) with threshold 31, parent fee 15, newborn credit 30, symmetric jungle and divisor-four waste transport. All 72 output rows matched the corresponding records from `eligibility.py --split`.

## Independent debit path

[check.py](check.py) creates two temporary source trees. One retains the study's post-birth adjustment. The other changes only three literals in the serial reference kernel, debiting each parent 15 and crediting the newborn 30. Its study wrapper skips both parent refunds and the child rewrite. Both trees receive a read-only comparison hook at the end of each active tick. Neither the checked-in kernel nor the study code is modified.

[check.cpp](check.cpp) runs the two copies in lockstep. Each comparison includes the complete native state row, dense lifecycle records and counts, identity lookup, actions of previously live agents, intake, circuit alleles, hidden states, birth and breeding flags, previous and lagged feedback and measurement counters. Additional assertions check parent identity and uniqueness, zero age and fresh memory in newborns, and birth versus death identity in a reused slot.

| Phase across eight runs | Ticks compared | Decisions | Births |
| --- | ---: | ---: | ---: |
| Six training stages | 115,200 | 58,504,150 | 434,711 |
| Fresh transfer with feedback, frozen | 28,800 | 14,712,091 | 80,993 |
| Fresh transfer with feedback hidden, frozen | 6,113 | 1,252,487 | 10,278 |
| Fresh transfer with continuing mutation | 28,800 | 14,712,107 | 82,772 |
| Total | 178,913 | 89,180,835 | 608,754 |

The replay covered 604,658 deaths and 578,106 cases where a child reused the same slot in the death tick. Reconstructed parental balances immediately before payment ranged from 31 to 378, including 19,177 payments at the minimum. The oldest paying parent was 390 ticks old.

## Why the order works here

The native serial kernel resolves deaths before birth plans and chooses reciprocal mates before any fee changes. A parent can pay only once per tick. For an eligible balance `E` from 31 to 32,767, the temporary debit leaves at least one unit. The refund produces `E − 30 + 15 = E − 15`, between 16 and 32,752, within signed 16-bit range. The native tick finalizer reads no energy. The study refunds parents before observing their energy change, and a newborn cannot act before its credit is set. The family balance is unchanged.

This checks the serial experiment under the specified rules. It does not validate a GPU implementation or eligibility thresholds below the native fee.

## Reproduce

From this directory with Python and a C++20 compiler supporting `std::barrier`, use the existing split file to check the archived counters as well as the two implementations.

```bash
python3 check.py /tmp/duet-parity --split /path/to/split.csv
```

Omit `--split` for direct comparison alone. The process uses two CPU threads and writes `coverage.csv` and `stages.csv`. The latter includes the archived header only when a split file is supplied.

## How much did a newborn earn before its first payment?

This descriptive audit uses the same four development origins with cutoff 32 only. We repeat the full condition from [the earned protocol](../EARNED_PLAN.md), including the exact scattered transfer hosts. We count a first reproduction only if both birth and first payment fall in the same window. Individuals alive at the start of a window cannot enter its cohort. A slot reused after a death starts a separate account under the new ID.

**Signed harvest** is all positive intake minus all spoiled intake before the first payment. **Net gain** further deducts one unit for each non-rest action and the native movement costs, including blocked attempts. We match the resulting balance to the native energy before each action until first reproduction. The mating action is rest. The balance immediately after first payment must be `30 + net gain − 15`. We also check age against the recorded birth tick and reconcile the number of distinct first payments with the independent breeder counter.

| Transfer and window | Breeders / births | Median age in ticks | Median signed harvest | Median net gain | Net exactly 1 | Net ≥15 | Net ≥30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen, 1–1,800 | 7,758 / 18,533 | 85 | 80 | 58 | 30 (0.39%) | 90.3% | 78.2% |
| Frozen, 1,801–7,200 | 27,904 / 68,341 | 72 | 71 | 52 | 96 (0.34%) | 90.0% | 76.7% |
| Continuing, 1–1,800 | 7,936 / 18,967 | 80 | 77 | 54 | 47 (0.59%) | 88.1% | 75.4% |
| Continuing, 1,801–7,200 | 30,593 / 69,999 | 64 | 65 | 47 | 186 (0.61%) | 86.6% | 70.8% |

All 74,191 counted first payments required some earned energy. The minimum gain was one, as expected from the 31-unit threshold and 30-unit endowment. Most breeders had earned at least their own 15-unit contribution after expenses. During the late window this fraction ranged from 88.9% to 91.9% across the four frozen runs and 85.7% to 87.3% with mutation continuing.

These are pooled percentages of successful breeders. They do not describe the earnings of all newborns, and births near a boundary have less time to qualify. A net gain of 30 equals the initial endowment in size. It does not show the animal could have survived with less initial energy. The four reused origins do not provide independent confirmation.

Run `python3 ledger.py /tmp/duet-parity` from this directory. The script inserts a read-only observation hook in a temporary copy, runs only the two intact transfers and writes `breeders.csv` (one row per first payment), `windows.csv` (including repeat and pre-window parent counts), `earned-stages.csv` (headerless) and `payments.csv` (per-origin and pooled summaries). Start 0 denotes the initial 1,800 ticks and start 1,800 the final 5,400. Use `--score-only` to recalculate summaries. The 24 training rows matched the earlier split screen. All ten selected rows for the first origin also matched the earlier uninstrumented earned smoke run.

[The retrospective audit on all 96 confirmed origins](PAYMENTS.md) reports the larger replay separately.
