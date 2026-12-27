# How many recent balances support the selected population?

The [unforced study](../unforced/PLAN.md) is testing replication from
independent founders. This estimate asks a different question about
**one selected state**, the sole survivor with random policies in
[the 64-origin diagnostic](../launch/PLAN.md). Its original hazard
continuation was used during development. Full history survived,
the latest balance alone failed, and some intermediate perturbations
survived even where a less severe one failed. We suspect sensitivity
to the treatment of missing inputs. Do not infer the population's
optimal memory length from a single cutoff.

## Fixed design

Regrow seed 2001120458 through 57,600 ticks. Preserve all fields, agents,
sensors, population and native clocks. On the original continuation,
verify all measurements from the full and latest-only paths against
the diagnostic with counterfactuals. Exclude that continuation from
inference. Then branch the same state across **32 fresh hazard maps**
with seeds 3120000013 + 3217 × i for i from 0 to 31. They determine
the phases and realized spoilage of site blocks from the first challenge
decision. The original seed still governs the native kernel, policy
inheritance and structural changes. Use 384/1024 risk, 14,400 ticks and
both mutation systems. Never replace losses. Repeat technical failures
only with identical inputs.

For each hazard map score from the most recent 1, 2, 3, 4, 5 or 6 actual
balances. Fill inaccessible history by repeating the oldest accessible
reading. At six every circuit already has full history, so use the
unaltered path. Additionally try 2 and 3 readings with state initialized
to zero just before the retained sequence. Do not overwrite factual
circuit updates. Recompute the alternative from the inputs recorded on
the actual, possibly diverged path. Neither method is a neutral way to
remove information from every circuit. Both can change cancellations
and score margins. A change in mortality measures the effect of this
perturbation, not a pure estimate of information content.

## Paired decisions

Use survival at tick 72,000. Run ten paired two-sided exact sign tests
on the discordant continuations, with Bonferroni adjustment and adjusted
p below 0.05. Compare every adjacent pair with repeated padding (more
history minus less), then 6 versus 2 and 6 versus 3. Compare 3 versus 2
with zero initialization, then full history versus each zero-initialized
condition. Treat a full versus reduced advantage as robust to initialization
only if it passes under both padding rules for that cutoff, with
the same favorable sign. Report all wins, losses and ties. No monotonicity
constraint. Do not claim independence of ancestry or generalization to
other lineages.

```bash
h=examples/research/duet/experience/horizon
python3 "$h/study.py" horizon.csv > effects.csv
python3 "$h/study.py" horizon.csv --check > checked.csv
```
