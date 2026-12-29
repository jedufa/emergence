# The same inherited rule helps or hurts depending on the world

[Plan](PLAN.md) · [Results and build fingerprints](results.json) · [Lineage](../descent/README.md)

An evolved four-state controller from one selected digital population
was transferred to four historical W32 bodies. It had developed with
interruptions of one, two, four or five ticks. Here all gaps lasted
three, six or nine ticks. Each body was tested with both starting
signs. Two unannounced switches also occurred away from interruptions.

**When food changed at interruptions, the controller was right at all
70 reached resumptions. When the relationship stayed the same, it was
wrong at all 70.** Two of 72 scheduled offers went unreached per
condition. These are repeated decisions across the same bodies and
one controller. The table follows all eight copies per cell.

| Gap | Food through gap | Correct / reached | Erased | Keep preference | Net energy | Keep preference net | Deaths intact |
|---:|---|---:|---:|---:|---:|---:|---:|
| 3 | Reversed | 24/24 | 12 | 0 | 764 | 516 | 0 |
| 6 | Reversed | 24/24 | 12 | 0 | 749 | 501 | 2 |
| 9 | Reversed | 22/22 | 11 | 0 | 720 | 491 | 2 |
| 3 | Stable | 0/24 | 12 | 24 | 516 | 764 | 0 |
| 6 | Stable | 0/24 | 12 | 24 | 501 | 749 | 2 |
| 9 | Stable | 0/22 | 11 | 22 | 491 | 720 | 2 |

Energy sums cover the entire schedule including fatal actions, activity
and native upkeep. There is no separate experimental hardware charge.
The simple once-only competitor matched every trajectory. Toggling on
every blank matched on odd lengths and coincided with keeping the
preference at even length. Both predictions held. At the first
resumption, erasure changed four of eight decisions per schedule at
matched pre-choice inputs. Restoration preserved the whole path.

In reversing worlds the two unannounced change windows scored 115
and 116 correct of 128 at gap three, 115 and 110 at six, and 115
and 100 at nine. With stable interruptions these scores were 102 and
103, 102 and 97, 102 and 90. Even the best results leave the
once-only rule fully sufficient. The cell inherits how to use gaps.
It acquires a preference through its own experience. It does not
infer which interruption rule this new environment follows.

## Checks

Both native builds produced byte-identical transcripts. The independent
reader reconstructs the stock, observed energy changes, life, charges,
scores, seven-way winner, ages and private updates. Two reader errors
were corrected against the unchanged transcripts. The even-length
toggle comparison must use the holding rival. Replaying two readings
must use actually observed rises, including no rise after rest, rather
than the potential quality of food left untouched.

From the repository root, choose a new private directory outside the
checkout. Both commands use the archived four W32 entry identities.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.extra.witness
d=$(mktemp -d)
python3 -BS -m "$m.native" "$d"
python3 -BS -m "$m.audit" "$d" > "$d/recount.json"
cmp "$d/recount.json" examples/research/duet/autopilot/lifetime/d2/colonies/extra/witness/results.json
```
