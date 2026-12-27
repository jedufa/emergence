# Auditing establishment under different inheritance rules

The [design](PLAN.md) and [supplement](COMPONENTS.md) fix the starts, contrasts and interpretation.
The [opening screen](../opening/PLAN.md) supplies the initial conditions,
action rule and matching controls. Only serial CPU builds are used.
The native engine and all other studies remain unchanged. The simulations
need little-endian Linux, a C++20 g++ and Python 3.10 or later. Analysis
and evidence checks need just Python and its standard library.

## Repeat from the repository root

Use an empty output directory. Each command runs one worker.

```bash
e=examples/research/duet/experience/assembly
python3 "$e/run.py" assembly-data
python3 "$e/run.py" assembly-data --components
python3 "$e/run.py" assembly-data --alternate
python3 "$e/analyze.py" assembly-data
python3 "$e/analyze.py" assembly-data --verify
python3 "$e/test_inherited_policy.py"
```

The verify command also works on the archived assembly directory without
recompilation. It checks all raw rows, regenerates the six summary tables
and compares them byte for byte. It checks the fixed prior panel projection
and matches new runs at indices 0, 32, …, 224 against the alternate build.
A full archive digest is separate from semantic validation. To replay just
one matched origin, pass its zero-based index to `--one`. For example,
`python3 "$e/run.py" small-data --one 0` writes 24 records for seed
4180000033. The simulation always starts at founder initialization.

## What the interventions change

[run.py](run.py) builds disposable copies of the research headers and
native W32 serial kernel. It reuses the opening experiment’s two versions
of the mating predicate. One maps gather to rest only while testing mate
eligibility. The other changes both eligibility tests explicitly.
All accounting sees the real actions. A temporary change in the call to
the serial kernel makes native mutation and segregation independent of
the switch for extra mutation. The latter also controls point mutation
and size changes of the two silent size counters. Both switches leave
ordinary transmission active. At the end of the opening every world
continues with the same living agents, resources and absolute time.

[world.cpp](world.cpp) uses the engine’s whole-copy capability in whole,
founder, linked and mirror. It clears the block recombination bit. Simply clearing
the bit alone would always read homolog zero. Whole-copy instead uses the
child’s block-zero draw for all 16 blocks. In the block treatment each
block uses its own draw. In either case one bit selects the first parent’s
copy and another selects the second parent’s. The extra circuit is always
a separate transmitted strand. Neither kind of mutation replaces a parent.

For every birth the observer independently decodes the native random
draws, checks all 256 inherited alleles, and reconciles native edit and
recombination counters. The native edit threshold is 2,048 out of 65,536
per copy per locus. For founder and mirror, after validating native segregation,
a separate counter draw with domain 0x71d2e6 selects a parent. In mirror flip the parent bit. Copy its
unchanged random policy to both homologs, rebuild expression and mask the
clock. The child cannot act or mate until the next step. This changes
which action policy passes on. It leaves the two physical parents, native
trait inheritance, placement and transfer untouched. No policy is chosen
by how well it gathered or whether its descendants survived.

## Reading the evidence

The main panel and supplementary components file each contain two rows per seed and rule, even when the second
interval has no activity. The first interval covers steps 1–2,400. The
second covers 2,401–4,800. The prior file has the full rule on 16 known
starts. Its original 89 columns including 512-step digests reproduce the
matching rows of the opening screen. The alternate file repeats eight
fresh seeds under each of the 12 rules. In the supplement, the primary
implementation suppresses whole classes of native mutation draws before
application. Its alternate takes all native draws and suppresses only
the application and counter increment. The trait and policy addresses
are unchanged. The supplementary comparisons are in
`res/components.csv`. The two founder paths are in `res/chance.csv`.

| Measurement | Definition |
| --- | --- |
| state | SHA-256 of the entire native row followed by living extra strands, silent counters, controller working values and observation buffers in slot order at the endpoint. |
| prefix | Opening screen digest through step 512 or death, including all intervening lifecycle events. |
| first_rest, first_two | First step in this interval with a rest/rest birth, and first such birth to two nonfounders. Missing events are zero. |
| rest_two | Rest/rest births with both parent IDs above 256. |
| first_closed, closed_two | First step and count for births whose two parents both have IDs greater than the last assigned by step 2,400. |
| breeders | Distinct agents born and becoming parents in this interval only. After closure they are ordinary recruits. |
| policy_hits, trait_hits | Native point hits on policy and trait copies. These include edits to masked or unexpressed loci. |
| mosaic | Policy strands differing from **both** of the transmitting parent’s strands before mutation. This counts allele changes by reassortment, including in the masked lane. It cannot count source switches at identical alleles. |
| novel | Newborns whose packed native action coefficients after expression and masking match none of the 256 founder matrices. Midpoint averaging alone can create such a matrix. |
| rest_novel | Rest/rest births with at least one such parent. Different matrices need not cause different actions. Extra circuits and body traits are outside the matrix comparison. |

The full and early records must match through closure. So must mix and
late. All twelve must agree on opportunities leading to the very first birth.
Absolute child IDs are a clock for birth order within one world. After
histories diverge the same ID in two worlds may denote different families.
We do not treat these agents as matched individuals or independent data.

In `res/totals.csv`, columns without `total_` count worlds with a positive
measurement. Columns with that prefix sum events, elapsed steps, decisions
or debits. In `res/opening.csv`, classify the opening as no births, births
without a resting pair, resting pairs always involving a founder, or a
resting pair of two nonfounders. These groups are selected by early
outcomes and comparisons across them are descriptive. All planned tests
in `res/effects.csv` include all 256 matched starts. Their means are
differences of binary rates. Exact tests use discordant pairs only.
