# A tracker advantage persisted for 4,096 ticks in new populations

[Design fixed before the run](FRESH_PLAN.md) · [CPU intervention](fresh.cpp) ·
[Independent snapshot checks and analysis](fresh.py) · [Historical timing study](README.md)

After introducing the same newborn with and without its naturally evolved
tracker edit, **36.3% versus 27.7%** of trials still had family members after
4,096 ticks. The difference was **8.60 percentage points**, with an approximate
95% interval from **7.53 to 9.66 points** across independent origin pairs.
This clears the two-point threshold chosen for further investigation.
The question was whether acquiring these rules could help a family persist
when given a place. This experiment supplies no general intelligence score.

## What we counted

The historical result was already known. We generated 1,024 new pairs of
populations using the same D2 laws and different seeds. For each of the
2,048 populations the instrumented run matched the unchanged simulator's
three census records byte for byte, including early extinctions.

- 742 donors never supplied a tracker gain. In the other 282 we selected
  the first gain in birth proposal order, including newborns immediately
  displaced in the original history.
- Of the 282, 34 recipients were extinct by tick 4,096 and three more by
  tick 65,536.
  This left 245 eligible pairs. Eligibility was established before reading
  any continuation. All assignments remain in the detailed receipt.
- We kept the newborn's body, initial memory and destination slot fixed.
  Each recipient was observed early and late. Within each observation
  16 new futures began with matched food, placement, mutation, newborn
  sign and regime streams. Schedules, descendants and later draws could
  diverge after different actions.
- The 7,840 matched comparisons comprised 1,926 with family on both sides,
  920 with family only for the edited table, 246 only for the parent table
  and 4,748 with neither. The mean paired difference is 674 / 7,840.
  The standard error of 0.54 percentage points uses 245 pair averages.
  Neither individual births nor continuations inflate the independent count.

A family includes descendants that subsequently changed rules. Of the 2,846
edited trials retaining family, 2,543 retained an uninterrupted tracker
line. In the silent-control arm the parent and its silent edit agreed on
family presence in all 7,840 trials. The observer also compared an undone
introduction with the unchanged recipient through the first 512 ticks,
including all random streams.

## Opportunity and advantage answer different questions

At 512 ticks the edited family was present in 3,211 versus 2,634 trials,
a 7.36-point difference. At 4,096 ticks the younger crowds gave 2,082
edited survivals versus 1,740 parent survivals in 3,920 paired trials.
The mature crowds gave 764 versus 432 in the same number. The younger
background helped both tables considerably. The additional advantage of
the edit was similar across ages, 8.72 and 8.47 points. The experiment
did not set an equivalence margin for that comparison.

We know these edits sometimes appear naturally. The measured effect here
conditions on a gain and a living paired recipient, and grants the newborn a
place. It does not estimate the chance of producing or keeping a tracker
from scratch. A different parent table, placement law, cost of memory,
founder distribution or environment may yield a different effect.
The contrast changes the whole consequence of the inherited bit, including
what later mutations can reach. It cannot attribute the benefit uniquely
to a particular memory update. All results remain specific to D2.

## Reproduce

From the repository root, save the sealed JSON outside the checkout.
The second command regenerates the entire planned sample.

```sh
python3 -BS -m examples.research.duet.eimf retrospect fresh --jobs 2 --details > "$work/fresh.json"
python3 -BS -m examples.research.duet.eimf retrospect --verify "$work/fresh.json" fresh --jobs 2 --details
```

Set `work` to an existing external directory. The receipt includes input
digests, both origin IDs, gain identities, eligibility, ordered trial
counts and the two age-specific diagnostics. No GPU or gateway is involved.
