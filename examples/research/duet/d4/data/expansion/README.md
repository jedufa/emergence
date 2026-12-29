# The rotating scattered expansion

[Design](../../expansion/STUDY.md) · [Second prediction](../../expansion/GENERALIZE.md) · [Assignments](../../expansion/README.md) · [Autopilot](../../paired.md)

Interim. The first 512 of 2,048 matched founders have complete
published reference results. Keep later blocks in admission order.
The conditioning and private-ledger limitations in the design apply.
This prefix is the fixed panel for the functional assay.

| World | Assigned | Alive at 2,400 | At 4,800 | At 57,600 | At 72,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed clusters | 512 | 200 | 179 | 177 | 177 |
| Rotating, scattered | 512 | 101 | 86 | 85 | 0 |

All 85 rotating entrants were lost after the original pressure
increase. Nine carried a directional subtraction in at least one row.
The two changing-environment survivors in the earlier two 64-founder
panels should be understood against this failure rate. The
[challenge calibration](../../gradient.md) reuses these entries without
altering the expansion.

## Evidence map

- [First 1,024 worlds](g1/worlds/results.csv) include early extinctions.
  [Entry and end counts](g1/worlds/circuits.csv) include empty populations.
- The [index](g1/worlds/index.json) contains the four independent
  Assist receipts, model records and Autopilot outputs. The keys
  in each table section map contiguous groups of rows to their blocks.
  The original CSV header and each section recover the exact block
  file. No controller records are included.
- CPU execution used [f743b8f](https://github.com/jedufa/emergence/tree/f743b8fd4d64bf557d2bc14b8637a678fca71c7b).
  [81697c2](https://github.com/jedufa/emergence/tree/81697c21fecc5910a04fa75feb3cd1063d7cdfb8)
  is the assessment reference. Subsequent changes to physical validation
  have been checked for agreement on the completed blocks. No raw
  restart images are shipped. Replay from the published assignments.

From the repository root, recompute the joins, validate the table
digests and reconstruct the pooled summary.

```sh
python3 -BS -m examples.research.duet.d4.expansion.archive verify examples/research/duet/d4/data/expansion
```

## Diagnostic panel

The [independent functional probe](g1/readings/readings-functional.csv)
varied the preceding energy observation while holding the latest fixed.
At entry, 7,044 eligible tests produced 59 changed actions. Fifty-one
favored gathering after gain and five favored gathering after loss.
Gains and losses both occurred in two founders. Only eight of the 85
entrants had a gain-favoring switch at this sample. The [later
samples](g1/readings/index.json) are repeated observations from
different population lifetimes.

Seven entrants carried the [narrow](g1/interventions/narrow-cases.csv)
and nine the [wider](g1/interventions/wide-cases.csv) direct subtraction.
No strict hit occurred. Founder 1162947519 survived only in the shifted
reference, and restricting scoring to two observations rescued the
original placement but lost the shifted one. Retaining individual
placements avoids a misleading net tie. This diagnostic panel is
nested within the full study.

To restore the per-block inputs to an empty path for later assays,
replace `verify` above with `restore` and append a new output directory
outside the checkout. The result is a set of analysis inputs. Native
restart requires the original work directory with its exact build,
receipts and sealed state.

## Halfway check

Across [blocks one through four](g1/worlds/results.csv) and
[blocks five through eight](g2/worlds/results.csv) there were 367
fixed and one rotating survivor from 1,024 matched founders. There
were 366 fixed-only, zero rotating-only and 658 tied pairs. The
first strict [narrow hit](g2/interventions/narrow-cases.csv) in
1169510073 occurred among 18 eligible rapid entries, out of 170
entrants and all 1,024 allocations. No [wide hit](g2/interventions/wide-cases.csv)
occurred in 20 eligible entries. This prefix did not trigger stopping.

In both exposed placements for 1169510073 the intact population
survived. Latest-only and silencing the directional row each killed
both copies. Keeping only that row preserved both. The unrelated-row
test preserved both despite altering scores. Keeping every directional
subtraction instead killed both, a failure of the proposed generalization.
The [minority study](../../minority.md) asks how two additional
readouts could change this result. This comparison concerns survival
of descendants. It does not show improvement during an individual's life.

## Through twelve blocks

[The next 512 pairs](g3/worlds/results.csv) brought the running total
to 1,536 matched founders. There were 563 fixed and two rotating
survivors. The second strict [narrow case](g3/interventions/narrow-cases.csv)
was 1175623137. The [single-carrier tests](../focal/README.md) include
both cases and the original discovery. The remaining four blocks are
outside those selected tests.
