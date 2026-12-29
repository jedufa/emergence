# The original order bought time in every quarter

29 December 2026 · [Prospective plan](PLAN.md) · [Results](results.json) ·
[Supplemental pilot question](pilot/PLAN.md) · [Individual D2 studies](../../../autopilot/lifetime/d2/README.md)

The [follow-up on exchange at birth](transmission/README.md) uses
six more panels to separate the effect of replacing an earlier
observation from the effect of exchanging controller rows.

**All 12 planned duration differences favored the original reading
order.** This held for all three ways of adding a controller row
and all four disjoint schedule quarters. The second prediction remains
open. For every main comparison it is still possible that the branches
surviving only with the original order account for the entire margin.

## Extra challenge ticks per assigned origin

The challenge lasts at most 14,400 ticks. In a separate branch
use the second most recent balance in place of the third most recent
one. Compare each growth rule with itself. Development is shared,
so its duration cancels within that comparison. All 8,192 assigned
origins count, including losses before the challenge. Number
positions from one.

| Added row | 1–2,048 | 2,049–4,096 | 4,097–6,144 | 6,145–8,192 | Overall |
|---|---:|---:|---:|---:|---:|
| Blank | +194.84 | +172.36 | +196.99 | +252.65 | +204.21 |
| Copy | +323.99 | +230.60 | +303.53 | +254.31 | +278.11 |
| Fresh signs | +216.84 | +213.82 | +173.61 | +225.26 | +207.38 |

This is a stratification of a **known deterministic schedule**.
The [full totals](../lineage/TIME.md) were already available. These
are correlated comparisons within the original sample. Each quarter
uses the same origins across the three growth modes.

| Added row | Entered challenge | Survived ordinary | Survived substitution | Died in both challenges | Total extra ticks |
|---|---:|---:|---:|---:|---:|
| Blank | 1,842 | 121 | 1 | 1,721 | +1,672,899 |
| Copy | 1,841 | 164 | 0 | 1,677 | +2,278,279 |
| Fresh signs | 1,839 | 121 | 0 | 1,718 | +1,698,876 |

## Can survivors explain it all?

Each ordinary-only survivor contributes at most 14,399 extra
ticks. Subtract this maximum for all such survivors from the
measured advantage. If the remainder is positive, the population
pairs dying on both branches must have gained time **in aggregate**.
The bounds are conservative. They say nothing about the identity
of any one carrier.

Every quarterly interval crosses zero. The least negative lower
bound was −2,281 in the first fresh-sign quarter. Two finer intervals
are informative. On positions 793–1,024 under blank growth, 46
populations entered and just one survived with the ordinary order.
The 14,799 extra ticks exceed what that one survivor could contribute.
The other 45 pairs must have gained at least **400 ticks** in total.
In the first 792 positions with fresh signs, the corresponding lower
bound was **12,535 ticks** among 151 paired failures. Neither subgroup
counts as a positive main quarter. The [supplement](pilot/SUPPLEMENT.md)
proves a lower bound of 2,948 ticks for the next 754 after excluding the pilot.

## Execution and audit

The shared ERG worker completed all 18 new panels. Each submission
followed a fresh admission check and preflight, with at most one
of our jobs outstanding. Each verified export was checked for
identity, length, digest, completion and agreement across repeated
cells. The [reader](study.py) reconstructs all six duration totals
at each cut two ways, checks inclusion in the old schedule and
preserves the incomplete historical 5,120-origin comparison.
The older [two failed attempts](../transfer/INCIDENT.md) were
neither retried nor imputed.

* 135,168 assigned world rows across 1,056 batches
* 1,408,034,819 physical ticks and 1,860,884,894 logical ticks
* 2,921.90 active seconds, 3,778 reported seconds and no new failed attempts
* 481,890 physical ticks per active second across these panels

Sharing development saved about 24.3% of logical work. Active time
does not measure whole-device utilization or a CPU speedup. The
additional pilot panel is accounted separately. No individual choice
or new D2 controller ran on this population instrument.

From the checkout root, run
`python3 -BS -m examples.research.duet.experience.erg_memory.d2.study`.
Use `--exports` with the original private directory for the optional
raw export checks. The public plans and checked projections suffice
to reproduce the recorded comparisons.
