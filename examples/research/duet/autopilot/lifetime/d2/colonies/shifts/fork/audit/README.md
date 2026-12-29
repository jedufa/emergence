# Independent check of the first corrected prediction

[Protocol](../PLAN.md) · [Published counts](../counts.csv) · [Audit receipt](results.json) · [Roadmap](../../../../../../../../../../ROADMAP.md#start-here)

**All 44,160 paired rows reproduced byte for byte.** The checker
reimplemented the controller, random draws, costs, offspring placement,
mutations and lineage accounting without importing the simulation or
its observer. It ran the two worlds together and checked equal focal
food, rule and blank schedule through their shared time, plus equal
energy before the first return. It retained every immediate removal.

- Checked all 6,144 historical snapshot lines against the confirmation
  ledger. Separately rebuilt 56 original prefixes from founder seeds.
  Per founder scheme these included 16 retained cases chosen by a fixed
  hash, earliest and latest retained cases, eight hash-chosen assignments
  without an opportunity, and all same-tick losses. All 36 retained
  worlds matched in every slot. The four losses and 16 absences also
  matched. Other original prefixes were not independently regenerated.
- Recomputed all 1,380 pool-by-rate rows, totals, means, standard errors
  and paired signs. The first return was jointly reached on 7,810 of
  8,480 tapes with duplicated founders and 2,430 of 2,560 with
  unrestricted founders. For each tape reachability agreed across all
  four rates. The effect reversed when the next switch was guaranteed.
- At the ordinary rate, correcting the prediction gave 1,439 additional
  direct births with duplicated founders and 455 with unrestricted
  founders. A descriptive split puts 53 and 18 of those differences on
  the first return itself, and 1,386 and 437 later in the continuation.
  These are net differences over all tapes, without conditioning on
  post-treatment survival.

## Scope of the causal claim

Eligibility already requires surviving a specific error after a hidden
switch. The intervention isolates the acquired prediction given that
history and the corrected food preference. It preserves energy, genome
and competitors. New tapes allow subsequent competition and replacement
to differ, so this is a total effect over 128 ticks under the specified
future law. It cannot identify any historical birth caused by memory.

The family measure counts the focal and surviving descendants from
births after the fork, including mutants. Earlier children are unmarked.
Direct births count even immediately displaced children. The paired
sign tests use pools as units and condition on non-ties. The two
founder schemes share seed IDs and continuation tapes. Keep them
separate. Failure to establish an effect at the fair rate does not
establish equality.

## Recheck

From the repository root, `python3 -BS -m unittest examples.research.duet.autopilot.lifetime.d2.colonies.shifts.fork.audit.test_audit`
checks the public summary and small synthetic trials. To reproduce the
full check, supply the two original or regenerated private folders to
the checker. One process runs at a time.

```sh
p=examples/research/duet/autopilot/lifetime/d2/colonies/shifts/fork/audit
d=$(mktemp -d)
python3 -BS "$p/audit.py" "$frames" "$paired" > "$d/results.json"
cmp "$p/results.json" "$d/results.json"
```
