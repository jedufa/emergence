# A single family changed its preference once and failed on return

The selected [random-policy history](../random_pair/RESULTS.md)
continues from tick zero without a supplied action, teacher, controller
replacement or a saved population. The selection rule was fixed before
the original panel. This follow-up was proposed after seeing the
first period of the selected family. A means alternating blocks, B
ordinary blocks. The clock input was suppressed. The identical pair
of original founders 45 and 46 occurs in every survivor's pedigree at
both 72,000 and 144,000. Subsequent generations are free to change.

## Test inherited choices on common examples

Positive preference means more gathering after a gain followed by
a loss than after a loss followed by a gain. Tests of the inherited
controller clear its working state and present 48 standardized cases
per individual, each in all four orders of two ±6 harvests. Use the
agent's own native policy in the primary result. This construction
holds the current balance fixed. It does not measure the proportion
of successful forecasts in the real environment.

| Time | Setting | Living | Cumulative births | Preference | Earlier gain effect | Recent gain effect |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 72,000 | A, high risk | 509 | 210,767 | +.915 | +.860 | −.055 |
| 144,000 | B, high risk | 496 | 420,289 | −.817 | +.071 | +.888 |
| 201,600 | A, mild | 512 | 574,703 | −.241 | +.349 | +.590 |
| 206,471 | A, high risk | 0 | 579,411 | — | — | — |
| 316,800 | Longer A, mild | 512 | 878,499 | −.148 | +.330 | +.478 |
| 323,630 | Longer A, high risk | 0 | 884,528 | — | — | — |

The final two rows belong to an [extension](TIME.md) designed after
the [original failure](PLAN.md). Its first 201,600 ticks matched.
The last two columns were added after inspection. They estimate
the effect of changing one harvest from loss to gain while averaging
over the other. Their difference equals the signed preference. A
positive preference alone can also arise by avoiding recent gains.
Here the earlier and recent effects exchanged prominence across the
first two periods. Neither version met the full return criterion.
These are changes across generations, without evidence of individual
learning.

## Unchanged histories and controls

* Under alternating timing throughout (AAA), 512 agents remained at
  216,000 after 617,613 births. Scores were +.915, +.966 and +.981.
* Holding risk high at the first change (fixed) yielded extinction at
  74,117. The break between timing and intensity changes mattered.
* Both history restrictions failed on private copies of the first
  two hard challenges. They lasted 829 and 1,110 ticks against 14,400
  intact in A and 873 and 6,040 against 14,400 in B. On the final
  return all failed, with 3,770 and 4,615 ticks against 4,871 intact.
  The intact observation path matched the run without copies exactly.

## Extra time and different future risk maps

Sixteen alternative mild maps start from the same world at 144,000.
Each has one independent hard map shared across its four waits. Every
source was alive at the start of every challenge. The preference is
measured immediately before that challenge. Missing an earlier-gain
majority did not preclude benefiting from access to an older reading.

| Mild wait before challenge | Preference >.10 | Preference <−.10 | Survived out of 16 | Surviving map indices |
| ---: | ---: | ---: | ---: | --- |
| 0 | 0 | 16 | 0 | — |
| 57,600 | 0 | 13 | 5 | 2, 7, 11, 12, 14 |
| 115,200 | 0 | 14 | 3 | 9, 12, 13 |
| 172,800 | 0 | 15 | 6 | 3, 7, 9, 10, 11, 15 |

At the longest wait all 16 two-reading copies and all 16 third-only
substitutions failed. All six surviving maps therefore lost survival
under either restriction. Waiting longer did not consistently rescue
the same map. None of these maps adds another independent origin.

## Replay

The first command follows the planned history with 84 windows and
no copies. Replace ABA with AAA, fixed, fork or long for individual
alternatives. The second runs the whole experiment and checks the
direct descendant of the [near panel](../random_pair/RESULTS.md).
Checks include all windows, the common-context counts and the
per-window founder bitsets. They are summaries rather than hashes
of every native state. The [native replay](../native_return/PLAN.md)
also checks state and lifecycle tapes.

```bash
e=examples/research/duet/experience
python3 -B "$e/return_path/replay.py" --mode ABA
python3 -B "$e/return_path/study.py" histories histories-out --simulate --direct one.csv
```
