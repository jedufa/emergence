# The rotating scattered expansion

[Design](../../expansion/STUDY.md) · [Second prediction](../../expansion/GENERALIZE.md) · [Assignments](../../expansion/README.md) · [Autopilot](../../paired.md)

[Completion receipt](completion.json) covers all 16 blocks; the archived
ledgers reproduce its aggregate census and the independent build receipt
comparisons. The receipt is checked by the archive regression suite.

## Primary result

All 2,048 matched starts ran in order. The 4,096 worlds accumulated
74,571,177 ticks and 34,660,444,192 decisions. No case was excluded.
The [full audit](audit.json) keeps early losses, interventions and
resource measures. Founder independence is scoped to the [checked
inventory](../../expansion/README.md). Private device reservations
were unavailable.

| World | Assigned | Alive at 2,400 | At 4,800 | At 57,600 | At 72,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed clusters | 2,048 | 795 | 732 | 730 | 730 |
| Rotating, scattered | 2,048 | 411 | 334 | 331 | 4 |

There were 728 fixed-only and two rotating-only survivors, two in both
and 1,316 in neither. Rotation with scatter reduced survival by 35.45
percentage points, with 1,318 ties and a two-sided paired sign probability
of 9.45 × 10⁻²¹⁵. Both geometry and timing change in this contrast.
The earlier [four-layout experiment](../discovery/structure/README.md)
isolates those factors. All four moving survivors came from the
[second](g2/worlds/results.csv), [third](g3/worlds/results.csv) and
[fourth](g4/worlds/results.csv) groups. The [first](g1/worlds/results.csv)
was also the fixed functional diagnostic panel.

## What the population counts conceal

| Measure | Fixed | Rotating scattered |
| --- | ---: | ---: |
| Populations with a birth | 2,042 | 2,027 |
| Total births | 208,256,484 | 57,616,199 |
| Median births per start | 91 | 28 |
| Median action entropy, bits | 1.947 | 1.970 |
| Median distinct harvested sites | 351 | 268 |
| Actual moves to a different cell | 62,856,287 | 42,667,528 |
| Repeated harvests | 4,558,745,127 | 1,661,301,990 |
| Returns after leaving | 1,614,609 | 906,321 |
| Median longest parental path among entrants | 953 | 708 |

Among entrants the median share of decisions at harmful sites was
2.64% versus 12.94%. The median fraction of repeated harvests that
followed a departure was 0.030% versus 0.044%. Most repeat visits
consisted of staying put. Across the complete histories of entrants,
the median gather rate after gain versus harm was 24.7% versus 74.5%
in fixed worlds and 26.1% versus 24.3% in moving ones. These are
conditional rates. Differences in place, stock, survival and the
composition of the population can all change them.

## First 512 pairs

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

## Registered interventions after all 16 blocks

At entry, 65 fixed and 33 moving populations had a directional
comparison in the first two private rows. The wider screen found 117
and 43 respectively. By the end, two of 730 surviving fixed worlds
and all four surviving moving worlds had the narrow form. This is
strong enrichment among a tiny selected group. Occurrence alone is
a poor predictor. Only four of 33 moving populations with the form
at entry survived.

Every eligible moving population was tested in the original and
shifted placement. The table gives **resident counts at 72,000**.
Each pair of numbers follows that placement order. All copies allow
reproduction with mutation frozen, and keep the original width charges.

| Founder | Intact | Latest only | Last two | Narrow row silent | Narrow row only |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1169510073 | 512 / 501 | 0 / 0 | 509 / 512 | 0 / 0 | 512 / 445 |
| 1175623137 | 512 / 512 | 0 / 0 | 512 / 512 | 0 / 0 | 512 / 512 |
| 1189257667 | 479 / 512 | 0 / 0 | 496 / 491 | 452 / 468 | 445 / 443 |
| 1189946885 | 88 / 475 | 0 / 0 | 506 / 466 | 0 / 0 | 512 / 0 |

All eight intact survivors lost occupancy with only the latest reading,
but retained occupancy with the last two. Removing just the positive
bite from all private scoring also lost all eight. These are paired
diagnostics of four selected populations. Earlier information could
matter in other environments or to endpoints other than occupancy.

- **Narrow recurrence.** The [strict test](../../replication/PROTOCOL.md)
  passed for the first two rows in 1169510073 and 1175623137.
  That is 2/2,048 assigned (0.098%, Wilson 95% interval 0.03–0.36%),
  2/331 entrants (0.60%, interval 0.17–2.18%), and 2/33 carriers.
  Unrelated outputs were available in 51 of 66 copies but altered
  scores in only 30. Null controls have uneven exposure.
- **Failed generalization.** There were 24 moving populations with
  qualifying rows beyond the original two. The occurrence prediction
  held, but the wider intervention found only 1175623137. There was
  no additional strict case. Wider unrelated controls were available
  in 69 of 86 placements and changed scores in 40.
- **Last-block exceptions.** In [1189257667](g4/interventions/narrow-cases.csv)
  removing the first directional output left both placements alive.
  In [the wider assay](g4/interventions/wide-cases.csv) removal left
  the original alive. In 1189946885 retaining only the comparison
  failed to rescue the shifted placement. Both fail the strict rule.
  Both were marked by Autopilot for negative immediate or lagged
  signals. A local gather/rest comparison ignores future exploitation,
  carrier turnover and changes to other actions.
- **Less familiar reversals.** The shifted-only survivor in the first
  panel was rescued at the other placement with two readings. The
  [minority test](../minority/README.md) shows that the sign of a
  population effect in two placements can reverse in a broader test.

One founder contributed both placements and many related carriers.
The row checks do not show that learning occurred, that two observations
always suffice, or that more recurrence would be better.
