# First payments in the 96-origin earned panel

**Retrospective accounting.** The [prospective protocol](../EARNED_PLAN.md) tested transfer and information use. These measurements were requested afterwards. They reuse its 96 pairs and provide no additional independent starts.

The first reproduction of an individual born within a scoring window is one observation. Count its signed harvest as successful intake minus spoiled losses. Subtract the non-rest action costs and native movement debits to obtain net gain. The check compares that sum against actual energy on every surviving step before first payment. On the first mating tick the chosen action is rest. A newborn starts with 30 units, qualifies at 31 and pays 15. Its post-payment balance must equal `15 + net gain`.

**Across 1,826,188 qualifying first payments, every breeder had positive net gain.** Only a one-unit gain is required by the threshold. In the late window, 88.83% of frozen breeders and 85.70% of breeders with ongoing mutation gained at least their 15-unit contribution.

| Transfer and window | First breeders / births | Median age in ticks | Median signed harvest | Median net gain | Net exactly 1 | Net ≥15 | Net ≥30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen, 1–1,800 | 186,700 / 449,014 | 85 | 80 | 56 | 0.52% | 89.04% | 76.36% |
| Frozen, 1,801–7,200 | 687,465 / 1,655,205 | 69 | 69 | 50 | 0.50% | 88.83% | 73.93% |
| Continuing, 1–1,800 | 191,813 / 456,811 | 80 | 75 | 52 | 0.64% | 87.61% | 73.86% |
| Continuing, 1,801–7,200 | 760,210 / 1,711,274 | 62 | 61 | 44 | 0.74% | 85.70% | 68.22% |

The late proportions reaching 15 units ranged from 85.86% to 91.57% across the 96 frozen hosts and from 80.95% to 89.13% with mutation continuing. Weighting each host equally gave 88.88% and 85.77%. The corresponding minimum host percentages reaching 30 units were 63.51% and 62.09%.

The table pools all first-time breeders across origins for its percentages. Births close to the window boundary have less time to qualify. Agents born before the window and founders are excluded. The late window starts with all existing agents ineligible for this count. Their behavior, physical state and feedback memory continue.

A gain of at least 15 covers one parental payment in value. A gain of at least 30 equals the initial endowment. Energy is fungible. These observations cannot tell us what would happen if the initial endowment were reduced or withheld.

## Verification

The code follows unique IDs across slot reuse. It checks birth tick, native age, energy accounting, and the number of distinct breeders. Every birth contributes two parent events, classified as first in-window reproduction, later reproduction, or a parent already present at the boundary. All six source stages and four recipient windows per origin had to match all 40 columns of the original CSV exactly. All 960 stage rows matched. The comparison covers the full condition with intact feedback, with mutation off and continuing.

From this directory use Python 3.10+ and a C++20 compiler. The first command builds a temporary instrumented copy of the earned study. The second audits the resulting individual records.

```bash
python3 replay.py /path/to/earned.csv /tmp/duet-payments --jobs 2
python3 retrospective.py /path/to/earned.csv /tmp/duet-payments
```

Per-origin files have three row types. A stage row retains the original format. Rows starting with `first` and `window` use the column order in [ledger.py](ledger.py). The final `payments.csv` contains per-origin and pooled summaries. The start values 0 and 1,800 mark the two windows. Run `python3 -m pytest -q examples/research/duet/experience/parity/test_payments.py` from the repository root for synthetic fixtures.
