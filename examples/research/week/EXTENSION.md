# Did the same origins recover and keep breeding?

The [snapshot reader](SNAPSHOT.md) compares mean outcomes after 1,500 and 6,000 test ticks. Two questions require the original paired rows.

* Among origins where the intact arm was behind at the early observation, how many led at the late observation?
* How many children were both born and became parents during the additional 4,500 ticks?

The first answer is exact. The second is bounded because the saved counters omit each parent's birth date. Both diagnostics are retrospective. They do not change the campaign or its decision criteria.

## Run on a committed prefix

Use a separate checkout with [extension.py](extension.py) on the host holding the raw chunks of the `05e90fb` campaign. From that checkout's repository root, for the first 1,048,576 worlds, run

```bash
python3 -B -E -s examples/research/week/extension.py --cycles 1024
```

This needs Python 3.10 or later and its standard library. The GPU job may continue. Set `--cycles 4096` for the first 4,194,304 worlds. A cycle contains 64 settings with one matched 16-arm origin per setting. The reader includes every start, including extinction before the switch. It rejects incomplete prefixes.

The default input is `~/.local/share/emergence/w32-week`. Use `--root` for a custom campaign location. The reader creates `~/w32-extension-1024/` for the example above. Use `--output` to choose another new directory outside the campaign and launcher cache.

This is a CPU-only, two-pass read. The first pass invokes [snapshot.py](snapshot.py) for validation, marginal results and a row fingerprint. The second streams the same prefix to recover individual pairings, checks the fingerprint and verifies all early and late win, tie and loss totals against the original reducer. Each pass validates the entire last touched chunk even when it extends beyond the requested prefix. Large runs can take substantial CPU time and disk reads. The reader writes only aggregate files. Compare the digest in `scope.txt` to the snapshot for the same cycle count.

## Read the paired results

Each row of `crossovers.csv` covers one setting and outcome. The nine sign combinations count origins. The first sign is early, the second is late. For example, `loss_win` counts origins in which intact evolution (8) went from strictly below to strictly above the best simple policy (16). To get the fraction recovering among initial losses, divide `loss_win` by the sum of `loss_loss`, `loss_tie` and `loss_win` when that sum is positive. The nine counts sum to `n`.

The comparator takes the maximum of clock (0), ordinary (1), hunger (4) and bias (13) separately for each origin, outcome and horizon. The winning simple policy may change. The three outcomes are distinct study-born children that reproduced (`breeders`), the subset born during testing (`test_breeders`) and whether anyone was alive (`survival`). Both breeding measures are cumulative. A reversal of the mean can occur with zero individual reversals.

## Bound reproduction by the new cohort

For each world let

* `A` be the population alive at the early observation.
* `U` be early test births minus early test breeders. This includes children that have already died without breeding.
* `B` be the increase in test births during the extension.
* `D` be the increase in test breeders during the extension.
* `T` be the increase in all study breeders minus `D`. These first-time parents were born in training.

Let `X` count children born in the extension who also became parents there. The [birth hook](overlay.hpp) counts each individual once upon first reproduction and resets its cohort and parent status on slot reuse. Hence `D − X` counts early test children that first reproduced later. They must be among the `U` children and still alive at the boundary. At least `T` of the `A` survivors are already accounted for by training-born parents. This gives the lower bound. Parent pairs are determined before any newborn can reproduce, so at least the last newborn cannot become a parent within the extension. This gives the upper bound.

```text
max(0, D − min(U, A − T)) ≤ X ≤ min(D, max(0, B − 1))
```

Each row of `bounds.csv` gives **integer totals over the same n origins**. Divide by `n` for means. The candidate is always intact (8). Controls include the four simple arms, their retrospective maximum (16), the simple arm with most training births (17, ties in order 0, 1, 4, 13), the supplied informed policy (2), and the three matched readout changes (9, 10, 11).

* For 16, maximize the four lower bounds and separately the four upper bounds **within each origin**. Its target is the best simple policy for this new cohort. Subtracting the early winner's count from the late winner's would mix policies and cohorts.
* For each origin, subtract the control upper bound from the candidate lower bound for `difference_low`. Reverse the endpoint choices for `difference_high`. Sum these paired limits across origins. A strictly positive lower total guarantees a positive observed mean difference under the recorded accounting.
* `certain_wins`, `certain_ties` and `certain_losses` count per-origin intervals strictly above zero, exactly zero and strictly below zero. The remaining intervals count as `unresolved`. Overlap with zero alone does not establish a tie.

These limits describe missing cohort information in the observed data. They need not be tight and do not quantify uncertainty across new origins. New breeders can die before the final observation. Compare survival separately. The counters record risky attempts, without measuring realized food intake. The [rest-only ledger](../duet/ledger/README.md) shows why reproduction alone gives limited evidence about feeding or adaptive behavior.

## Retrospective check on the independent CPU study

The [192-origin CPU study](CROSSOVER.md) used shorter horizons. Applying the same accounting to its 900- and 3,600-tick observations gives **1,479,584 to 1,530,011** intact children born and breeding in the intervening 2,700 ticks. The best simple policy per origin produced 70,669 to 83,584 such children. Delayed first reproduction by the early cohort cannot explain the entire intact advantage. The supplied informed policy still exceeded the intact policy on average.

| Comparator | Lower total difference | Upper total difference | Certain wins | Certain ties | Certain losses | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Best simple | 1,396,000 | 1,459,342 | 108 | 72 | 8 | 4 |
| Erased | 1,475,173 | 1,526,244 | 109 | 82 | 0 | 1 |
| Inverted | 1,361,589 | 1,416,582 | 106 | 81 | 4 | 1 |
| Unrelated new cues | 1,479,584 | 1,530,011 | 109 | 83 | 0 | 0 |
| Supplied informed | −775,315 | −647,797 | 46 | 25 | 90 | 31 |

These totals subtract each comparator from intact across all 192 starts. This added endpoint was examined after the original study. It leaves the [original decision](ACHIEVEMENTS.md) unchanged and uses no home GPU results.

To reproduce the table from the repository root, use the CPU `crossover.csv` from [confirm.py](confirm.py) at the location below or replace that path with the archived CSV. The fingerprint verifies the exact input.

```bash
python3 -B - /tmp/w32-crossover/crossover.csv <<'PY'
import csv, hashlib, sys
from pathlib import Path
from examples.research.week import analyze, extension

raw = Path(sys.argv[1]).read_bytes()
assert hashlib.sha256(raw).hexdigest() == "d2c6e39994b4179509ea2f6dc2455407393c582e4d847851626a42f6c1369a22"
data = {}
for r in csv.DictReader(raw.decode("ascii").splitlines()):
    data.setdefault((r["seed"], int(r["arm"])), {})[int(r["after"])] = r
groups = {}
for (seed, arm), rows in data.items():
    x = {k: int(rows[3600 if k.startswith("late_") else 900][k.removeprefix("late_")])
         for k in extension.INDEX}
    groups.setdefault(seed, {})[arm] = extension.breeder_bounds(x)
for arms in groups.values():
    arms[16] = tuple(max(arms[i][end] for i in analyze.SIMPLE) for end in (0, 1))
for arm in (16, 9, 10, 11, 2):
    intervals = [(a[8][0] - a[arm][1], a[8][1] - a[arm][0]) for a in groups.values()]
    wins = sum(lo > 0 for lo, hi in intervals)
    ties = sum(lo == hi == 0 for lo, hi in intervals)
    losses = sum(hi < 0 for lo, hi in intervals)
    print(arm, *map(sum, zip(*intervals)), wins, ties, losses, len(groups) - wins - ties - losses)
PY
```
