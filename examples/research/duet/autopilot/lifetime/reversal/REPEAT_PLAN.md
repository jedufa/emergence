# Repeated schedules · fixed diagnostic v1.2

Can the noisy contingency comparison be estimated over several
independently randomized lifetimes of the same frozen policy? Use exactly
eight pairs per synthetic policy, all initialized afresh. Each individual
copy still gets one lifetime and only its own information. This measures
a strategy's repeatability. It cannot certify what happened in one trial
and must not multiply the founding denominator. The cost is eight times
the paired probe, including every negative case. This is separate from
the pre-existing native assignment and does not change any v1 verdict.

Freeze 100 panels per task. Panel i uses the eight consecutive generator
indices from 38100001 + 8i through 38100008 + 8i, for i in 0 through 99.
No previously exposed schedule indices. Cross all 12 v1.1 policies with
the same assigned schedules within each task. Use the fixed task, sensing,
age-free software controls and gap checks of [v1.1](PAIRED_PLAN.md).
No tuning, resampling, omitting failed lifetimes or substituting a later
trial. Classify a strategy once per eight-pair panel.

1. Require the complete original screen and positive proxy net under both
   mappings in at least six of eight paired lifetimes.
2. Sum each v1.1 paired margin separately over **all eight**, keeping
   each reversal separate. Require at least 26 more hits out of 256
   (at least ten percentage points) in each of the six comparisons.
   Preserve the per-pair optimum shortcut. Report the first pair too.
3. Require at least 90/100 detections for each known positive and no
   more than 5/100 false flags per other policy, with at least 90/100
   complete panels in each task. Stop on any incomplete record. Repeat
   in a fresh process. Show 95% Wilson intervals per strategy. These
   observed point targets and deterministic streams are engineering
   checks. They do not provide simultaneous confirmatory bounds.

Check a separate development-only panel from the first eight original
development indices for plumbing. Keep all synthetic results separate
from living trajectories and from the 512 assigned native origins.
