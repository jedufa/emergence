# A fourth balance mattered under high spoilage

For founder **1667406903**, reducing spoilage alone restored survival
on both fields. Pooling storage costs alone rescued the original field
but left the alternate population extinct. The [prediction](PROTOCOL.md)
about survival on **both** fields held. The one-field rescue rules out
a stronger claim that billing made no difference.

We selected this history because substituting the latest balance for the
fourth had changed 9,553 sampled decisions during development. Despite that
sensitivity, the intact population died on both challenge fields. The
[energy pilot and panel](../../README.md#what-evolved-with-only-a-balance-reading)
supply two comparisons. This is exploratory D3-C work on three previously
studied histories, with no new founders or population-level test.

## What changed survival?

- At risk 384, pooling let **467** agents in the focal history reach
  the end on the original field. That rescue disappeared when we
  substituted the fourth balance or flattened extra timing during scoring.
  Under individual billing at risk 384, all three versions died.
- Under either billing rule at risk 384, **1647111814** required both
  intact timing and an intact fourth balance in these tests. **1668221172**
  also depended on its fourth balance despite never having usable extra
  timing. Its ordinary paths can still carry older observations. Its
  intact and flattened records agree exactly under all conditions.
- At risk 144, every branch finished at capacity. Survival stopped
  distinguishing the interventions. For example, with individual billing
  on the original field of 1667406903, substituting the fourth balance
  changed 500,694 score vectors. The population still reached 512. The
  intact branch paid 463,847 energy units, the substitution branch 160,099.
  These totals reflect divergent histories, not just the price per slot.

Lowering spoilage changes which food blocks are usable. The billing
intervention reallocates the bill. Mutation stays frozen in every
challenge. Neither rescue identifies why a useful calculation was rare
during evolution. These three histories cannot estimate its frequency.

## All endpoints

Each entry gives **final population / challenge ticks**. Each pair of
columns belongs to one scoring rule. O is the original field and A the
alternate. All branches start from tick 57,600 of the same development
within each history. Risk is the spoilage threshold out of 1,024.
Fourth replaces the fourth-most-recent balance with the latest at scoring.
Flat disables extra timing at scoring. Neither changes what the memory
queues store or the price formula.

### 1667406903 and alternate field 1677406925

| Risk | Billing | Intact O | Intact A | Fourth O | Fourth A | Flat O | Flat A |
|---:|---|---:|---:|---:|---:|---:|---:|
| 144 | individual | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 |
| 144 | pooled | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 |
| 384 | individual | 0 / 2,504 | 0 / 1,749 | 0 / 1,084 | 0 / 918 | 0 / 778 | 0 / 927 |
| 384 | pooled | 467 / 14,400 | 0 / 2,485 | 0 / 886 | 0 / 1,071 | 0 / 758 | 0 / 776 |

### 1647111814 and alternate field 1657111834

| Risk | Billing | Intact O | Intact A | Fourth O | Fourth A | Flat O | Flat A |
|---:|---|---:|---:|---:|---:|---:|---:|
| 144 | individual | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 |
| 144 | pooled | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 |
| 384 | individual | 512 / 14,400 | 512 / 14,400 | 0 / 1,060 | 0 / 1,226 | 0 / 587 | 0 / 793 |
| 384 | pooled | 512 / 14,400 | 494 / 14,400 | 0 / 636 | 0 / 1,400 | 0 / 665 | 0 / 873 |

### 1668221172 and alternate field 1678221194

| Risk | Billing | Intact O | Intact A | Fourth O | Fourth A | Flat O | Flat A |
|---:|---|---:|---:|---:|---:|---:|---:|
| 144 | individual | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 |
| 144 | pooled | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 | 512 / 14,400 |
| 384 | individual | 512 / 14,400 | 512 / 14,400 | 0 / 893 | 0 / 977 | 512 / 14,400 | 512 / 14,400 |
| 384 | pooled | 512 / 14,400 | 512 / 14,400 | 0 / 884 | 0 / 709 | 512 / 14,400 | 512 / 14,400 |

## Evidence and reproduction

On 28 December 2026 three CPU workers completed both builds and checks
in about 227 seconds. Each build reproduced all three parents, including
their five historical branches, and ran all 72 challenges. Per build the
challenges covered 730,239 world ticks and 357,284,962 decisions. The
[main](data/main.csv) and [alternate](data/alt.csv) tables matched byte for
byte. Both contain every charge, altered-score count and endpoint digest.
An altered score vector can leave the winning action unchanged. See the
[counter dictionary](../../REPLAY.md#reading-the-evidence).

For each build, [independent decoding](../readings/cells.py) checked
75 snapshots with 26,561 live agent records and 112,555 hidden cells,
including pending queues. Agreement across builds cannot exclude errors
shared by the source. The [source identity](data/identity.json) binds the
[dated protocol](https://github.com/jedufa/emergence/commit/b2fb047284816d4468d01299fdace090ac00ecae),
runner, transformed sources and both parent tables. The [summary](data/summary.json)
commits the table hashes. The public audit checks these files. Regenerate
the private snapshots for the cell check.

From the repository root with Python 3.11+ and a C++20 compiler, run the
first three commands for the published tables. The rest simulate again on CPU.

```sh
python3 -BS -m tools.eiel assist investigate balance
d=examples/research/duet/experience/duplication/delay/matched/balance
python3 -BS "$d/test_balance.py"
work=$(mktemp -d)
python3 -BS "$d/study.py" "$work/replay"
python3 -BS "$d/audit.py" "$work/replay" --record
python3 -BS "$d/audit.py" "$work/replay" --cells
cmp "$d/data/main.csv" "$work/replay/main.csv"
```
