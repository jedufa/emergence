# Did the longer pulse still win on new fields?

Each follow-up takes an original field where a shorter disruption ended in extinction and a longer one led to survival. A duration is the number of challenge ticks for which the agent’s second balance replaces its third at action scoring. Each branch has its own copy of the same starting population. A longer pulse surviving does not mean that an extinct branch revived.

## Reading the evidence

Read the frozen [selection rule](PLAN.md) before the results. Each output folder in `retry/` has a `plan.json` with the full grid’s candidate list, chosen pair per selected founder, new field keys, branch schedule and input fingerprints. The original, selected reversal is not part of the replication counts.

In `fields.csv`, read the four counts of agents still alive at the end of each challenge together.

| Column | Condition |
| --- | --- |
| intact | Normal access throughout |
| sustained | Access restricted throughout |
| short_end | Access restored after the shorter pulse |
| long_end | Access restored after the longer pulse |

A matched control requires intact survival and sustained extinction. The other control groups are both extinct (`intact_failure`), both surviving (`sustained_survival`), or only sustained surviving (`sustained_only`). The order label describes the pulse outcomes independently. Longer only is a reversal, shorter only is the opposite direction, and both surviving or both dying are ties. A matched reversal rate of null means that none of the controls matched.

For the conditional result use `report.json → per_origin → [founder] → by_control → matched`. The top-level counts describe all origin–field combinations. Repeated fields are shared across the selected founders within each block. Each history has one evolutionary origin, regardless of how many branches were measured. A negative repeat is evidence about the selected durations and fields. Neither a tie nor failure to reproduce on eight fields establishes that reversals are impossible.

The raw `records/` contain one canonical zlib-compressed JSON record per origin, field and duration. The journal binds them to the plan and links each batch to the preceding field. Auditing checks the source survey, original pulse records, matched release censuses and every saved branch against its journal receipt. It cannot locate the first causal decision from the sparse census alone.

## Verification and restart

Use the autopilot root and Python 3.10+ on Linux. For read-only checking, no compiler is needed.

```bash
python3 -B -m unittest reversals.test_study
python3 -B -m reversals.study samples/A release/A retry/A --index 0 --jobs 2 --audit
python3 -B -m reversals.study samples/B release/B retry/B --index 1 --jobs 2 --audit
```

For a new completed source cohort, replace all three cohort labels consistently and assign a unique field block index. Use `--plan-only` instead of `--audit` to persist the selection and complete schedule without launching any branch. Then repeat the command without either flag to run on CPU with C++20 g++. An interrupted run resumes using the same command and folder. A missing completed record, changed design or mismatched summary stops verification. A cohort with no original reversals produces an explicit empty report and zero new measurements.
