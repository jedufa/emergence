# Prior success changes the response to the same loss

[Plan](PLAN.md) · [Frozen choices](selected.json) · [Fresh ledgers](results.json) ·
[Exact expectations](../horizon/PLAN.md) · [Living copies](../sampling/PLAN.md)

The best of 3,981,312 rules gathers at the start. After a gain it
immediately tries again. **After a loss it refuses the next sixteen
offers if the symbol has never paid, but only six if it has ever
paid.** Once set, this bit never clears. No later loss changes it.

This result depends on an explicitly supplied clock, a binary
measurement of net energy and a small set of possible waiting times.
The agent does not need to evolve a timer, arithmetic or a new
connection. Selection receives only total energy across a mixture
of stationary, slow and fast changes. All three winning codes were
unique in their respective classes.

| Rule | Codes | Training net | Response to loss |
|---|---:|---:|---|
| Full | 3,981,312 | +4,739 | Wait 16 until the first gain, then 6 |
| One-step update | 995,328 | +4,277 | Wait 6 initially or after a gain, 5 after a loss |
| No history bit | 1,728 | +4,027 | Always wait 6 |

The one-step rule can condition its delay on the preceding sample,
but writes its new bit from just the latest gain. Both restricted
rules have all the same available delays and gather again immediately
after a successful sample. Permanent refusal is an option.

## Pooled advantage, uneven benefit

Each regime below has 256 new tapes and opposite starting values,
49,152 turns in total. The first three rows receive equal weight
for the planned comparison. The four lower rows are transfer tests.
Erasure preserves the delay just written and clears the private bit
before it can influence a subsequent sample. A sham copy preserves
every full trajectory.

| Regime | Full | One-step | No bit | Erasure | Retry three |
|---|---:|---:|---:|---:|---:|
| Stationary | +62,976 | +45,056 | +48,640 | +62,976 | +30,720 |
| Slow | +22,938 | +28,586 | +24,350 | +21,901 | +15,617 |
| Fast | −13,896 | −8,795 | −8,916 | −39,403 | −14,503 |
| Random 10% switches | +1,192 | +6,965 | +6,156 | −12,339 | +5,145 |
| Stationary then slow | +45,932 | +37,440 | +37,786 | +47,089 | +23,171 |
| Slow then stationary | +36,921 | +36,914 | +36,926 | +43,396 | +23,232 |
| Independent offers | −60,489 | −62,940 | −62,584 | −55,280 | −68,830 |

In the first three rows full earned **+72,018** across 147,456 turns.
The one-step rule earned +64,847 and no-bit +64,074. Full could pay
an extra 0.04863 or 0.05387 units per turn respectively before those
observed advantages vanished. The stationary comparison alone
contributed +14,336 versus no-bit. Full **lost** to both controls on
slow and fast changes separately. Stationary sequences simply repeat
the two possible histories. The 256 paired results there provide no
independent variation.

## What the flag buys

When the same symbol has paid and later fails, it cannot have been
stationary under these deterministic rules. An initial run of losses
leaves that possibility open. The selected rule takes fewer expensive
samples while the symbol might be permanently bad. Experience of a
gain changes the time to the next sample after a subsequent loss.
This interpretation does not require the controller to represent an
explicit belief about volatility.

In the stationary regime erasure has no effect. In fast reversals
erasure loses a further 25,507 units, yet the stronger one-step
heuristic outperforms full. When changes stop halfway, the full rule
cannot forget a prior gain and erasure earns more. These are reasons
to compare against simple alternatives as well as against impairment.

Run `python3 -BS -m examples.research.duet.autopilot.lifetime.d2.patience.select`
from the repository root with C++17 to check the search. Use the
sibling module `patience.run` to reproduce every comparison. The
search charges a full tape of rests and replaces sampled positions
by their energy differences. Independent chronological playback and
two builds agree. The tests include an identical-cost loss followed
by different retry decisions after selectively clearing the bit.
