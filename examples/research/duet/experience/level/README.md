# Can the agent use its energy level without a supplied change sign?

**Exploratory result on four previously used starts.** One inherited population survived 3,600 ticks when the circuit received a recentered version of the same coarse energy bin already available to the policy. Removing recurrence eliminated this success. Two survived with the finer integer level, and those populations could also survive without recurrence. These outcomes motivated the [separate prospective design](PLAN.md).

## Development screen

We reused the four development keys from [screen.py](../screen.py), all with eight-tick hazard blocks and circuit mutation rate 8 per 1,024. Starting from zero circuit weights for each treatment, evolve for 14,400 ticks and transplant to a fresh host as in the [change-sign experiment](../PLAN.md). The risk ladder and final exposure of 384 per 1,024 are unchanged. Mutation stops at transfer. Births, segregation and selection continue. A missing donor supplies standard blank founders.

Here E denotes ending energy and F the native feature, integer E divided by eight minus 16, clamped to a signed byte. Only the same surviving individual observes a reading. Its effect begins at the next decision. The second input is a constant one except where indicated. The final three columns count surviving recipients out of all four starts. Blinding sets only the first input to zero. A recurrent cut retains the latest reading.

| Reading | First input | Living sources | Intact | Blind | Cut |
| --- | --- | ---: | ---: | ---: | ---: |
| Change, second input zero | Sign of change | 4 | 4 | 0 | 4 |
| Change with bias | Sign of change | 3 | 3 | 0 | 3 |
| Both inputs zero | 0 | 0 | 0 | 0 | 0 |
| Bias only | 0 | 0 | 0 | 0 | 0 |
| Native | F | 0 | 0 | 0 | 0 |
| Centered | F + 12 | 2 | 1 | 0 | 0 |
| Coarse | F + 12 clipped to ±1 | 0 | 0 | 0 | 0 |
| Fine | E − 32 clipped to ±3 | 0 | 0 | 0 | 0 |
| Raw | E − 32 | 2 | 2 | 0 | 2 |

No recipient survived an independently redrawn hazard each tick or removal of both circuit inputs. Delaying the first reading by one additional observation preserved four change-sign populations, three with change and bias, and one with the raw level. All other delayed arms died.

Centering the native feature changes its scale relative to the small bias weights by shifting the zero point. It adds no information. In contrast, the raw and fine readings can distinguish values that share a native bin. A policy can exploit that precision directly. The table cannot establish whether a representation is superior.

## What the centered success did

Source 1050006346 transferred to host 1060006556. The recipient ended at 512 agents and produced 20,225 children that themselves bred during the 3,600 ticks. Removing the level, cutting recurrence or delaying the level gave 684, 1,334 and 2,329 respectively. All three controls died.

For a diagnostic action test, hold the agent's current energy E, native inputs and earlier hidden state fixed. Compare two preceding energy levels, E − d and E + d, using the actual size d of a recent change. Replay the two updates and observe whether gathering wins. The [protocol](PLAN.md) specifies sampling, eligibility and checks. On 4,556 eligible live comparisons, the agent gathered only after a rise in 727 cases and only after a fall in 4, a net difference of **15.87 percentage points**. The cut gave zero switches. At founding, before selection and using d = 4, the counts were 163 and 5 out of 1,792 comparisons.

This is evidence that the earlier level can affect action. It leaves open how the circuit uses that dependence. Scoring as if the two latest energy readings were identical, while preserving older state and normal updates, still gave 20,722 breeding children and 512 survivors. In the other centered case with a living donor, this intervention rescued a failed transfer. Eliminating recurrence changes more than the previous reading. These results do not show that the circuit computes a difference or that the exact preceding level improves reproduction.

## Reproduce the development cases

Use Python with NumPy and g++ with C++20. Run from this directory. The two optional reference flags compare the original counters where available. We matched 24 earlier ladder records and 22 records from the two 3,600-tick rehearsals. Repeating the two selected treatments with the instrumented code reproduced all 88 overlapping records.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 measure.py /tmp/level.csv --ladder /tmp/duet/ladder.csv --smoke /tmp/duet/sense-smoke.csv
python3 compare.py /tmp/level-probes.csv --development
python3 -m pytest -q -o addopts= test_level.py
```

The `prev_*` and `after_*` columns describe actual energy changes even in level-only arms. They are monitoring counters. The only circuit inputs in those arms are the specified reading and constant.
