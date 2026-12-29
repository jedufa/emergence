# A change could happen twice at the start of a copied population

29 December 2026 · [Snapshot checks](results.json) · [Full sampled runs](sample.json) · [Noise study](../README.md) · [Variable pauses](../../length/README.md)

A replay with a second build disagreed with the original after the
65,536-tick warmup. In the standard build a pending blank still has
the old sign. In the alternate build the warmup applied the previous
rule when it scheduled that blank. Passing the second representation
straight to the continuation would apply that prediction again for
some living cells. Aggregate warmup counts could agree in spite of
the difference.

Commit 4e61041 restores the pre-blank sign on live copies with both
a pending blank and an active reversal rule in that build. The next
step is free to change the rule, exactly as in the standard build.
Only this conversion changes. We discarded the affected preliminary
alternate continuations. The original noisy and variable-length
ledgers used the standard build. We generated the [new replication](../../length/repeat/README.md)
and [changed length distribution](../../length/coverage/README.md)
with the corrected alternate build. No earlier four-state, three-scent
or GPU results depend on that conversion.

## Scope of verification

- Compared the full warmup ledgers and every occupied slot at the
  handoff across all 1,536 starts. The 350,198 live records include
  29,104 requiring sign normalization. Each comparison includes
  pool, slot, hidden sign, rule, state, energy, pending gap and
  heritable table. The distribution intervention reuses a subset
  of these starts. It has the same copying path.
- Extracted the payment and transition expressions from both source
  branches. All 221,184 combinations agreed across legal action rows,
  state, input, sign, access mask, one destination address at a time
  and all eight possible values.
- Recomputed the full recorded continuation with the corrected build
  for 24 original variable-length starts, including both exact-carrier
  populations, and 12 original noisy starts. Each ledger matched byte
  for byte. This last test samples the long runs. Only the handoff
  comparison covers every start.

Use these commands from the repository root.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.noise.boundary
d=examples/research/duet/autopilot/lifetime/d2/colonies/shifts/noise/boundary
python3 -BS -m "$m.check" --jobs 2 | cmp - "$d/results.json"
python3 -BS -m "$m.sample" | cmp - "$d/sample.json"
```
