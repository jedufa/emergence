# Does the harvest reading matter when the input sites stay available?

**20 of 128 populations survived with signed personal harvest. None
survived with a silent receptor.** Both conditions offered the same extra
input sites, timing mutations and storage tariff. Making those sites
available alone did not reproduce the survival advantage in this cohort.

[Registration before outcomes](https://github.com/jedufa/emergence/commit/7296d19e32235f14b528a4edb5d14ff4ac21644a)
· [Protocol](PROTOCOL.md) · [Paired outcomes](data/pairs.csv)
· [Audit and hashes](data/summary.json)

## The comparison

The [earlier study](../README.md) changed the reading and the set of sites
that could acquire timing mutations together. Here each of 128 fresh founders
started twice with energy, usable delays and the same additional receptor.
One supplied the signed amount each agent gathered after acting. In the
other, the [private CPU build](run.py) cleared the observed values immediately
after measuring harvest, throughout development and challenge. Actual food
effects and energy updates remained in force.

The first 2,400 ticks left the same 39 founders alive in each condition.
At 57,600, 31 entered the challenge in both, two with the reading alone,
one with silence alone and 94 in neither. At 72,000 on the original field,
20 survived with the reading alone, zero with silence alone, zero in both
and 108 in neither. All early extinctions count.

The registered difference was **+15.625 percentage points**. All 20
discordant pairs favored the reading. The single two-sided exact sign test
gave **p = 0.00000190735**, meeting the positive prediction. The conservative
95% interval was **+5.78 to +24.20 points**. Its lower end falls below the
12-point effect used for planning. The interval subtracts opposite bounds
of two 97.5% Clopper–Pearson intervals for the discordant outcomes. The
probability calculations assume independent exchangeable founders, while
the assignment schedule is deterministic.

## What differed during development

| Across 128 starts per condition | Signed reading | Silent receptor |
|---|---:|---:|
| Entered challenge | 33 | 32 |
| Lost before entry | 95 | 96 |
| Timing mutation opportunities | 10,916,728 | 10,637,628 |
| Proposals | 340,929 | 332,214 |
| Proposals with eligible sites | 157,340 | 105,308 |
| Physical timing edits | 95,211 | 61,156 |
| Edits affecting expressed timing | 75,890 | 54,405 |
| Transmissions of nonzero timing | 6,864,687 | 1,641,927 |
| Additional storage slot-ticks | 1,038,405,579 | 270,191,462 |
| Energy paid for rows and storage | 24,280,398 | 13,184,945 |
| Sampled late developmental decisions | 6,402,915 | 6,207,690 |
| Winner changed by replacing the third harvest | 575,926 | 0 |
| Winner changed by flattening extra timing | 707,453 | 5,058 |
| Winner changed by both probes separately | 400,281 | 0 |

These are descriptive totals. An inherited timing can pass through many
births. The same mutation and payment rules produced different realized
opportunities and costs as histories diverged. Even with the receptor
silent, altering timing changed some choices. Energy remained available.
There were no late challenge samples in the silent arm.

## Dependent challenge checks

All 20 signed survivors also survived intact on the alternate field. The
silent arm had zero survivors there. Substituting the latest harvest for
the third most recent at scoring left zero survivors on the original
field. In every silent history this substitution changed zero scores and
reproduced the intact branch exactly.

Flattening extra timing at scoring while keeping the queues and charges
left three signed survivors per field. Among the 20 intact survivors, 16
lost both fields. Founders 1707229982 and 1708563495 survived both flattened
fields, 1707772828 only the original, and 1708410082 only the alternate.
These branches share founders. They add no independent replication.

The experiment tests the effect of delivering a signal throughout life
and evolution. It leaves open which features matter, including sign,
magnitude and variation. It cannot establish individual learning, identify
a unique computation or show that this input is necessary in other settings.

## Verification and reproduction

The CPU runner took **900.39 seconds** with four workers, including compilation,
synthetic checks, controls and full alternate replay. The first build's
256 assigned histories and their branches executed 4,833,830 world ticks
and 2,207,618,780 agent decisions, excluding controls. Every alternate
counter and digest matched. Both builds share the scientific implementation.
Agreement cannot exclude a shared error.

The [identity](data/identity.json) binds the plan, source transformations,
runner and earlier controls. Both [signed](data/intake-main.csv) and
[silent](data/silent-main.csv) tables retain the native `intake` label
because both use law 3. Use the filenames to identify treatment. In each
build the unchanged driver reproduced the two archived ordinary controls
and matched timing witness 1687111920. The silent driver reproduced the
energy control. Before launch, a duplicate entry point prevented the first
synthetic probe from compiling. The corrected probe includes the existing
feedback definitions and verifies clearance of positive, negative and
stale readings without changing actual intake. All controls passed before
the new assignments ran.

Offline checks from the repository root require no simulation.

```sh
D=examples/research/duet/experience/duplication/delay/matched/signal
python3 -BS "$D/audit.py"
python3 -BS "$D/test_signal.py" -v
```

For a full replay use a fresh private directory. Tested on x86-64 Linux
with Python 3.12.16 and GCC 14.2.0. To resume an interruption, reuse the
same directory and runner. Preserve failure evidence if a check fails.

```sh
set -eu
out=$(mktemp -d)
python3 -BS "$D/run.py" --out "$out" --jobs 4
python3 -BS "$D/audit.py" "$out" --record
for f in "$D"/data/*; do cmp "$f" "$out/$(basename "$f")"; done
```
