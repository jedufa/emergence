# The local population survived after gathering parents lost eligibility

**All nine intact continuations survived after the mating restriction
was restored. Both memory restrictions killed the population on all
nine fields, with or without the change in mating.** This is one
selected population in several environments. It is an existence
example for the timing of the change, with no evidence of a general
advantage for one way of mating.

The [independent repeat](README.md#independent-repeat) produced a
survivor on seed 4271637354 under a fixed rule. Any gathering parent
could have at most two occupied cardinal neighbors. Its challenge
included a gathering parent in 8,252 of 30,259 births. We asked
whether continuing to allow that option was essential.

We [fixed the withdrawal and fields](LOCAL_FOLLOWUP.md) after seeing
this survivor. The driver grew the same random-policy population
from tick zero with empty extra strands and shared developmental
charges. At tick 57,600, all 512 living agents and their environment
continued into each comparison. As in the original run, the challenge
raised food risk and made charges personal. The only mating change
was to require two resting parents in the withdrawn branches.
For each condition we also ran copies that kept two readings or
replaced just the third reading by the second when scoring. Neither
affected the intact history.

## Survivors and failures

Intact columns give the number alive at step 72,000. Each restricted
column gives steps elapsed from 57,600 **until extinction**. The first
field is the original one. Alternative fields change only the key
used for the interleaved food process.

| Field | Keep intact | Keep two | Keep third replaced | Withdraw intact | Withdraw two | Withdraw third replaced |
|---|---:|---:|---:|---:|---:|---:|
| 4271637354 | 463 | 956 | 823 | 492 | 635 | 1,154 |
| 4060000011 | 474 | 647 | 1,098 | 447 | 660 | 1,030 |
| 4060010204 | 448 | 1,027 | 937 | 497 | 686 | 834 |
| 4060020397 | 489 | 747 | 748 | 510 | 725 | 690 |
| 4060030590 | 501 | 965 | 975 | 416 | 750 | 855 |
| 4060040783 | 512 | 1,322 | 1,122 | 430 | 942 | 934 |
| 4060050976 | 512 | 654 | 737 | 482 | 870 | 1,156 |
| 4060061169 | 504 | 1,159 | 782 | 505 | 777 | 1,109 |
| 4060071362 | 500 | 1,151 | 778 | 507 | 970 | 1,241 |

The original field had 492 living after withdrawal. Of them, 491
carried a structural path spanning three or more readings. There were
39,272 births in that branch. Across the nine intact withdrawal
branches **all 346,680 births involved two resting parents**. No pair
with a gathering parent was admitted, including in the restricted
copies after withdrawal. Across intact branches keeping the local
law, 246,113 births involved two resting parents, 83,802 involved
one gatherer and 6,350 involved two gatherers.

All 36 restricted branches ended within 635–1,322 steps. Together
the two-reading branches changed 194,454 score vectors with the
original rule and 182,475 after withdrawal. The third-reading
substitution changed 162,193 and 161,273, respectively. Neither
restriction establishes a unique mechanism. A change to a score may
leave the winning action unchanged, and after any changed action
the states can diverge.

## Reproduce

The [raw observations](withdrawal/panel.csv) retain 24 development
windows and four windows for each of the 54 branches. The
[episode table](withdrawal/episodes.csv) gives births, score changes,
time, population and decisions. Here hard means intact scoring, short
means two readings and third means third replaced. The K column
identifies the original rule. The withdrawn flag controls the change
at the challenge. This experiment reuses the repeat's selected
history, which counts only once in the main totals.

All 36 original records, including the two unmodified restriction
controls, matched the repeat. The [driver](withdraw.py) also reran
from birth using direct toroidal arithmetic to calculate free
neighbors and a separate mate-choice predicate, compiled at a
different optimization level. All 240 reporting rows matched byte
for byte. The panel SHA-256 is
`1743a839d9b356523d8f7fd6b952c56f797f1035478f266811052971abaf8a00`.

```bash
g=examples/research/duet/experience/opening/gradual
python3 -BS "$g/withdraw.py"
python3 -BS "$g/withdraw.py" --out fresh-withdrawal
python3 -BS "$g/withdraw.py" --alternate --out fresh-alternate
cmp "$g/withdrawal/panel.csv" fresh-withdrawal/panel.csv
```
