# More time permitting gathering parents did not guarantee survival

**The earliest successful date we tested was 16,800.** After that,
the population produced 165,747 children over 55,200 steps with
resting parents only. At tick 72,000 all 499 living agents had a
structural path spanning three or more readings. Restricting scores
to two readings or replacing the third with the second killed both
copies during the challenge.

This is a [timing experiment](CUTOFF_PLAN.md) on seed 4271637354,
selected because it had survived under a local mating rule and after
[withdrawal at 57,600](LOCAL_RESULTS.md). All starts used the original
food field, independent random founder policies, empty extra strands,
shared developmental charges and personal charges at higher risk.
In each local history a gathering parent could have at most two
occupied cardinal neighbors. We changed eligibility to resting parents
only after different numbers of steps. None of the schedules altered
the later increase in risk or the payment schedule.

## Every tested timing

The first column gives the last step allowing gathering parents,
except in the three labeled controls. Birth counts cover the full
intact run. The two birth columns overlap neither in time nor action
but omit births to resting parents before closure. The deep column
counts agents with a structural path spanning three readings among
those alive at the start of the challenge. All nonempty challenge
populations started with 512 agents. The last column gives the living
count at 72,000 or the absolute step of extinction.

| Last allowed | Alive at 2,400 | Alive at 4,800 | Births involving a gatherer | Births after closure | Deep at 57,600 | Outcome |
|---|---:|---:|---:|---:|---:|---|
| Rest only throughout | 0 | 0 | 0 | 0 | 0 | Died at 413 |
| 2,400 | 268 | 0 | 1,429 | 68 | 0 | Died at 3,152 |
| 7,200 | 268 | 412 | 9,544 | 152,547 | 155 | Died at 58,604 |
| 12,000 | 268 | 412 | 15,394 | 141,832 | 418 | Died at 59,489 |
| 16,800 | 268 | 412 | 19,746 | 165,747 | 479 | **499 alive** |
| 21,600 | 268 | 412 | 23,087 | 110,682 | 450 | Died at 58,821 |
| 26,400 | 268 | 412 | 27,262 | 137,757 | 480 | **444 alive** |
| 31,200 | 268 | 412 | 30,005 | 81,244 | 485 | Died at 59,266 |
| 36,000 | 268 | 412 | 32,226 | 66,282 | 489 | Died at 58,769 |
| 40,800 | 268 | 412 | 34,732 | 88,712 | 503 | **456 alive** |
| 45,600 | 268 | 412 | 37,577 | 37,407 | 471 | Died at 58,880 |
| 50,400 | 268 | 412 | 40,114 | 23,368 | 452 | Died at 59,676 |
| 55,200 | 268 | 412 | 42,630 | 50,650 | 463 | **434 alive** |
| 57,600 | 268 | 412 | 43,779 | 39,272 | 502 | **492 alive** |
| Local throughout | 268 | 412 | 52,031 | — | 502 | **463 alive** |
| All gatherers through 2,400 | 0 | 0 | 40 | 0 | 0 | Died at 838 |

At cutoff 2,400 the population still produced 68 rest/rest births
before extinction. Every local history continuing through 7,200 or
later had 1,245 rest/rest births in steps 2,401–4,800 and reached
the challenge. The subsequent outcomes varied even at very similar
numbers of deep agents. For instance, 479 at entry after closing at
16,800 was followed by survival, while 489 after closing at 36,000
was followed by extinction in another 1,169 steps. Neither the number
of deep paths nor the amount of time with relaxed eligibility was a
reliable threshold in this selected origin.

The full [schedule table](timing/episodes.csv) retains changed-score
counts for both restrictions. All 13 challenge entrants had changes
under both restrictions, and all 26 restricted copies died. The
remaining three schedules were already extinct and provide no test
of memory dependence. The private branches do not feed back into
the intact history. Different dates allow different subsequent
population histories. This comparison does not locate a uniquely
sufficient date, prove that all intermediate dates fail, or identify
a single responsible mutation.

## Checks and reproducibility

The [driver](cutoff.py) regenerates every schedule from its original
seed. All measurements through each sampled cutoff agreed with the
continuous local history. There were zero admissions or parents
involving gathering after closure. The always-rest, continuous local
and all-gatherers opening controls matched the repeat. Closing at
57,600 matched the original-field withdrawal records. The
[576 reporting rows](timing/panel.csv) include all failed starts.
This study reuses the same seed and controls across dates.

The first script launch looked one directory too high when importing
the research package and raised `ModuleNotFoundError` before compilation.
Correcting the root index from 6 to 5 relative to the script directory
allowed the original plan to run in full. No history had started before
that repair. All 18 opening and follow-up unit tests passed.

```bash
g=examples/research/duet/experience/opening/gradual
python3 -BS "$g/cutoff.py"
python3 -BS "$g/cutoff.py" --out fresh-timing
cmp "$g/timing/panel.csv" fresh-timing/panel.csv
python3 -BS -m unittest examples.research.duet.experience.opening.test_opening \
  examples.research.duet.experience.opening.gradual.test_gradual \
  examples.research.duet.experience.opening.gradual.test_radius \
  examples.research.duet.experience.opening.gradual.test_withdrawal
```
