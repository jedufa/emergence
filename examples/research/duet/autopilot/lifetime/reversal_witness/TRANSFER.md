# A repeatable cycle on one example did not transfer reliably

**The constructed controller passed two of 800 unseen level schedules
and none of 800 order schedules.** Its two passes came from the
low-versus-high mappings. It did not clear a single eight-schedule
panel. The exact [development cycle](README.md) remains reproducible.
These results sharply limit what that example shows.

The [frozen transfer](TRANSFER_PLAN.md) tested the same synthetic six
rows in both CPU actor builds. All **12,495,184** private updates,
seven scores and winners agreed with the independent scalar reader.
Each schedule includes opposite histories and all control arms.
The four conditions reuse schedule indices. Count each separately.

| Condition | First change hits /25,600 | Second change hits /25,600 | Both proxy nets positive /800 | Both gaps passed /800 | Full screen /800 | Screen and paired margins /800 | Repeat panels /100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Level, any balanced mapping | 13,985 | 13,173 | 309 | 6 | 2 | 2 | 0 |
| Order | 12,557 | 12,821 | 57 | 0 | 0 | 0 | 0 |
| Level, low versus high | 16,808 | 13,630 | 799 | 15 | 7 | 7 | 0 |
| Same low versus high, cleared state | 12,662 | 13,783 | 115 | 1 | 0 | 0 | 0 |

All 100 panels per condition were complete. None passed even the first
paired trial when restricted to the first trial in each panel. The
best panel contained only one successful screen with positive nets,
short of six required. The two unrestricted successes, indices
58100494 and 58100759, are also among the seven in the restricted arm.
A positive net counts more correct than incorrect proxy choices.
It gives no assurance of selective recall after a gap.

## One tick matters

The first state variable updates to the latest reading minus its
previous value, with clipping. Repeated neutral inputs alternate its
value. The predeclared check below is conditional on the prepared
low-versus-high task.

| Gap lengths | Schedules | First gap passed | Second gap passed | Both gaps passed | Screen and paired margins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Even, even | 148 | 54 | 23 | 15 | 7 |
| Even, odd | 201 | 70 | 0 | 0 | 0 |
| Odd, even | 185 | 0 | 0 | 0 | 0 |
| Odd, odd | 266 | 0 | 0 | 0 | 0 |

All seven passes required two even gaps in this sample. Most even-gap
schedules still failed. Removing preparation also removed all full
passes in that arm. Nothing in this probe establishes reliable
adaptation on an unknown task or an evolved route to these weights.

## Evidence and replay

[Schedule counts](data/schedules.csv), [paired panels](data/panels.csv),
[trace digests](data/native.csv) and [totals](data/transfer.json)
are separate from all evolved origin records. The first command checks
schedule assignments, counters, paired decisions and repeated panels.
The second reconstructs both builds and every schedule.

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.reversal_witness.transfer
python3 -BS -m examples.research.duet.autopilot.lifetime.reversal_witness.transfer --replay
```
