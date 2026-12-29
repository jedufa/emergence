# The active arm's survival deficit

[Probe](PLAN.md) · [Spacing](GAPS.md) · [Factors](FACTORS.md) · [Transport](TRANSFER.md) · [Results](results.json)

**In both W32 fields, increasing the configured state count went
with lower active survival.** This is a result for the installed
D2 template with zero requested cost. Its arm labels cannot tell
us why. The active population in this engine is distinct from
the small evolving colonies used for the experience study.

## What repeated

The table gives active survivors out of the same 64 assigned
origins per row with D4 enabled. Mean gap length is three.
Each six-arm panel ran to 2,048 ticks or extinction.

| Field | Gaps | 2 states | 4 states | 8 states |
|---|---|---:|---:|---:|
| 15090929 | 3, 3, 3, 3 | 46 | 29 | 8 |
| 15090929 | 1, 5, 1, 5 | 48 | 31 | 8 |
| 16090929 | 3, 3, 3, 3 | 44 | 27 | 10 |
| 16090929 | 1, 5, 1, 5 | 52 | 33 | 10 |

The original eight-state active-minus-masked margin went from
−48 at regular spacing to −51 at uneven spacing. Active survival
was eight in both. The masked arm accounted for the difference.
Across the ten additional settings in the first field the masked
arm had more survivors all ten times. This included all six with
D4 off. In the first field's regular eight-state setting, 64 active
and 64 masked worlds survived at a 256-tick horizon. At 512 the
counts were 39 and 63, at 1,024 they were 12 and 59, and at 2,048
they were 8 and 56. The deficit is visible well before the last
endpoint. These are separate runs with different midpoint
checkpoints. The endpoint hashes do not establish trajectory nesting.

## What the bridge actually exposed

The same short traced experiment with four origins, four arms and
128 ticks returned matching full outcomes and checkpoint digests,
births, deaths, mutation counts and paired results on CPU and CUDA.
All 16 worlds survived. This checks parity on those assignments
only. The summary did not contain individual decisions. The new
private engine implementation was unavailable in the connected
public repository during the investigation. Do not equate active
with any specific evolved controller or infer an effect on learning
without checking its semantics and individual actions.

In all, 22 CUDA jobs committed 8,080 rows and 10,742,757 physical
ticks, with 14,845,952 assigned ticks and 259 reported seconds.
One CPU job committed 16 rows and 2,048 ticks in four reported
seconds. Small jobs include startup and are unsuitable for
estimating speedup. The authenticated summaries were checked
against the assigned plans, native receipts, artifact byte counts
and digests. The projections here omit gateway identifiers.
The EIMF replay result is the service's reported assessment.
These explicit origins share fields and are not certified fresh.

From the checkout run the confidence package's `native.report`
module. It verifies all parameters, paired survival arithmetic,
the shared probe and the derived results offline. Private original
exports are optional. The historical duration experiment is a
separate set of ten native jobs.
