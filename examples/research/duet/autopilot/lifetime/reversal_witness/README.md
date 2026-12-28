# A constructive detached reversal example

One legal six-row decoder repeatedly changes which cues elicit gather on
a selected [repeated-level schedule](../reversal/PLAN.md). This shows
that the detached interface permits the behavior. The cues enter the
recurrence twice before choice. A cue added only to a fixed linear motor
score would have a different constraint.

**Exploratory training.** We searched synthetic weights, base contrast
and conditioning values against development schedules, then simplified
a passing candidate from 12014 and checked this exact version. Earlier
search on 12010 and exploratory tuning across even gaps also used these
development fixtures. The controller was designed by hand and contributes
zero origins to the census. This construction establishes no mutation
path, frequency, separate test performance, viability or energy benefit.

## Why it switches

The [replay](witness.py) builds two 90-allele strands. The second is
zero. All alleles lie in −3…3. With the diagonal enabled and indices in
order, one scalar input x updates the six rows simultaneously, clipping
each result to ±1023.

```text
(a,b,c,d,e,f)' = (x−a, a−x, b, c−x, −a+b+c+d, x+a−b−c+d)
Δ = (gather − rest)/96 = 2 + sign(a) − 3 sign(c) + sign(d) + 3 sign(e) − sign(f)
```

Fixed base scores are (0,−32,−32,−32,−32,192,−32). Both native policy
copies could use (0,−1,−1,−1,−1,6,−1) on the constant feature 32 and
zeros elsewhere. The detached actor receives these scores directly.
Only gather has added motor weights. Gather (5) wins for positive Δ,
rest (0) wins ties and negative Δ. Seven synthetic readings of 41 from
zero yield (41,−41,0,−82,−82,41) and rest. This preparation is supplied
by hand. We have no living development trace for it.

Write A for the first row before a cue and u for the preceding reading.
Since b = −a and c = A−u at that point, two readings (x,x) give
(A,−A,A−x,−A−x,2A−3x−u,2x−u) before final clipping. The scalar check
guards the intermediate bounds needed for this identity on both
feedback histories. Clipping the final components preserves signs.
The actual decoder always clips. The next feedback r sets A to r−A.

* With u = 84 after a hit, A = 41 or 43 yields **0055** in increasing
  cue order (24,40,56,72). Each hit exchanges these two states.
  A = 113 or −29 similarly sustains **5500**.
* A wrong choice returns 12. For instance, 41 becomes −29.
  A subsequent hit on cue 24 then yields 113. Other transitions can
  take several errors. The rule has no access to the target or switch.
* Each neutral reading maps A to 48−A. An even gap preserves A, an
  odd one can disrupt it. Both leave u = 48. Preservation of A alone
  does not guarantee a correct response to every cue.

## Selected development fixtures

These are the six monotone level assignments in the development set.
Each pair reports the first and second changes. I and O are the
informative and opposite assignments. Windows are out of 16, tails
out of eight, paired probes out of four. The screen requires ≥12 in
every window, ≥6 in every tail and ≥3 at both gaps. The paired margin
is a separate [diagnostic](../reversal/PAIRED_RESULTS.md).

| Seed | Gaps | I window | I tail | O window | O tail | Probes | Screen | Paired margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12004 | 25,24 | 7,8 | 4,4 | 12,5 | 5,4 | 1,0 | fail | fail |
| 12006 | 25,25 | 11,7 | 6,5 | 6,12 | 5,7 | 1,0 | fail | fail |
| 12010 | 24,24 | 13,9 | 8,4 | 15,11 | 8,8 | 3,3 | fail | fail |
| 12011 | 25,21 | 7,8 | 4,4 | 9,8 | 4,4 | 1,0 | fail | fail |
| 12014 | 24,22 | 13,15 | 8,8 | 13,13 | 6,8 | 3,3 | pass | pass |
| 12019 | 22,24 | 15,7 | 8,5 | 7,15 | 4,8 | 1,0 | fail | pass |

On **12014**, the mappings reverse after choices 16 and 40. After the
first gap, I gives 0055 and O gives 5550. After the second, these swap.
At both gaps cue 56 is the sole pair failure. Zeroing either state gives 0000
by ties. Net proxies across all 64 choices are +54 and +52. In the
assigned orientation, steady scores 14,16, sham 13,15, shuffled 4,8,
noise 8,8, reset at changes 8,6 and diagonal off 6,7.

The v1 single-orientation margin **fails**. The fixed high-cue threshold
hits 16/16 after the first change, so even perfection cannot beat it by
two. The shortcut deltas are −3,+7. Combining both orientations gives
advantages of +13,+12 over shuffled feedback, +10,+12 over noise and
+10,+12 over the best shortcuts.

After choices 16 and 64, including feedback, **all six rows coincide**
within each history. I returns to (113,−113,29,−137,10,84) and O to
(41,−41,−43,−65,−134,84). By determinism, replaying trials 17–64 with
the same cues, reversals and gaps will reproduce the two transitions
indefinitely, with feedback earned afresh. This exact cycle supplies
no additional independent trials.

The [fresh transfer study](TRANSFER.md) found two successes in 800 level
schedules and none in 800 order schedules. No repeat panel passed.

## Replay

From repository root, omit `--native` for the fast scalar and dense
checks. With the flag, both CPU builds replay the seven conditioning
updates and all branches and forks for the six fixtures and their
mirrors. They match all 23,767 updates, including states, seven scores
and winners. The script pins the full trace digest.

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.reversal_witness.witness --native
```
