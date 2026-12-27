# Can gathering eligibility close gradually?

The [pilot protocol](PLAN.md) and [independent repeat protocol](REPEAT_PLAN.md)
compare four mating rules on separate panels of random policies. The
first letter of each arm gives the payment rule. P means personal charges
throughout. S shares the bill until the increase in risk at 57,600, then
everyone pays personally. Both use a one-unit charge with probability
expressed width divided by 128 per agent per decision.

* **R** requires both parents to rest from the beginning.
* **L** uses the same local rule throughout. A gathering parent may have
  at most two occupied cardinal neighbors at mate choice.
* **A** allows all gathering parents through 2,400, then requires rest.
* **T** changes the gathering parent's neighbor limit from four to three,
  two and one over four 600-step periods. Both parents must rest after
  2,400. This rule still uses a clock.

Every founder has its own random action matrix, copied into both
homologs. No founder has an extra memory unit. Agents still need 60
energy and contribute 15 each. No eligibility rule alters the food
benefit, damage or cost of gathering. Food risk rises from 144 to 384
per 1,024 at tick 57,600. We keep the 32 × 32 grid, empty-strand
growth law, six-unit ceiling, interleaved food and other assumptions
of the [earlier study](../LONG_PLAN.md).

## Pilot

**All 192 histories ended in extinction.** Of 24 origins, the taper
produced six established populations with personal charges and two
with shared charges. Abrupt closure produced five and four. None of
the eight planned tests passed. The two directions of change are
descriptive. The experiment is small for a rare endpoint.

| Rule | First birth | Alive at 2,400 | Established | Entered risk | Any deep path at entry | Alive at 72,000 |
|---|---:|---:|---:|---:|---:|---:|
| PR | 6 | 0 | 0 | 0 | 0 | 0 |
| PL | 24 | 4 | 3 | 3 | 0 | 0 |
| PA | 24 | 5 | 5 | 4 | 0 | 0 |
| PT | 24 | 6 | 6 | 6 | 1 | 0 |
| SR | 6 | 0 | 0 | 0 | 0 | 0 |
| SL | 24 | 4 | 4 | 4 | 1 | 0 |
| SA | 24 | 5 | 4 | 4 | 3 | 0 |
| ST | 24 | 3 | 2 | 2 | 2 | 0 |

All counts use the same 24 origins per row. Established means alive
at 4,800 with a birth between resting parents in steps 2,401–4,800.
L still permits some gatherers. A deep path spans at least three
readings and may be functionally silent. All restricted challenge
copies also failed. When the intact world dies too, the endpoint
does not identify a survival benefit from memory.

The taper reduced the count of gathering parents through step 2,400
from 33,130 to 17,609 under personal charges and from 27,097 to 13,609
under shared charges. A parent can appear repeatedly. The number of
births over the full history **rose** from 667,736 to 999,120 with
personal charges and **fell** from 667,163 to 347,956 with shared
charges. Those histories had different lifetimes. Total decisions
were 116.8 versus 171.0 million and 115.1 versus 59.1 million,
respectively. A count of births alone would hide the changes in
survival and in which parents could reproduce.

In all, 23 histories entered high risk. The intact records cover
1,466,689 ticks, 662,717,371 decisions, 3,798,304 births and 6,559,428
storage debits. Matched arms share starts. These figures exclude
private restrictions and control replays.

[Pilot totals](pilot/totals.csv) · [all outcomes](pilot/origins.csv) ·
[paired tests](pilot/paired.csv) · [raw fingerprints](pilot/records.json)

## Reproduction and audit

From the repository root on little-endian Linux, with Python 3.10+
and g++ supporting C++20, use a fresh output directory for each
simulation. The host driver makes temporary copies of the research
sources and changes the eligibility predicate there. No accelerator
or production build is needed.

```bash
g=examples/research/duet/experience/opening/gradual
python3 -BS "$g/audit.py"
python3 -BS -m unittest examples.research.duet.experience.opening.gradual.test_gradual
python3 -BS "$g/panel.py" fresh-pilot
python3 -BS "$g/panel.py" fresh-pilot --controls
python3 -BS "$g/audit.py" --raw fresh-pilot
```

The [driver](panel.py) reuses the [local census](../local.py).
The K column in the raw tables is a rule ID. R, L, A and T have IDs
0, 2, 4 and 5. The value 5 identifies the taper. No gathering parent
can have more than four neighbors. The first four gather_parents
columns with numeric suffixes count parents in each 600-step period.
The fifth counts the rest of the history. In the compact origin
records, rest_late, mixed_late and gather_late give births with zero,
one or two gathering parents after 2,400. Columns at2400, at4800,
entered and end give living agents at the four endpoints. In totals
they count worlds. The short and third columns refer to separate
copies that respectively pad all older readings with the second or
replace only the third with the second during challenge scoring.

The [audit](audit.py) reconstructs all 36 rows per history from
the numbered entered-window tables in order. It retains every
interval with elapsed time, including the one ending in extinction.
Thereafter the clock freezes, cumulative records persist and
activity is zero. Reconstruction matched all 6,912 pilot rows byte
for byte. For the first seed, an alternative degree calculation and
mate predicate matched all 288 rows. The original implementation
using only the clock matched 144 projected rows for R and A. Across
all matched A/T pairs the stored state and event digests through
step 512 or extinction agree, as do the gathering-parent counts in
steps 1–600. At each birth the simulator checks actual parent action,
neighbor limit, step, energy payment and child energy.

The audit without a raw directory regenerates the full panel, the
expected control rows, their fingerprints and all tables. Supplying
`--raw` also compares actual simulation bytes from all three runs.
All pilot checks passed with GCC 14.2.0. Matching the two controls
on the chosen seed alone does not establish equivalence on all inputs.

## Independent repeat

**A population survived without a clock in its mating rule.**
Seed 4271637354 started with 256 random policies. A gathering parent
always needed at most two occupied neighboring sites. The shared
early bill became personal at the risk increase, so the complete
ecology still had scheduled changes. By then 502 of 512 agents had a
path spanning at least three readings. At 72,000, 460 of the 463
living agents had such a path. Restricting scores to two readings
led to extinction after 956 challenge steps. Replacing just the
third reading led to extinction after 823. Those restrictions changed
21,832 and 18,296 score vectors respectively.

The local rule continued to admit gathering parents. During the
challenge, 22,007 births were to resting couples, 7,660 involved
one gathering parent and 592 involved two. Thus 27.3% of 30,259
births still involved gathering. The [withdrawal protocol](LOCAL_FOLLOWUP.md)
uses this selected population to test whether that option remained
necessary.

| Rule | First birth | Alive at 2,400 | Established | Entered risk | Any deep path at entry | Alive at 72,000 |
|---|---:|---:|---:|---:|---:|---:|
| PR | 22 | 0 | 0 | 0 | 0 | 0 |
| PL | 48 | 5 | 4 | 4 | 0 | 0 |
| PA | 48 | 14 | 12 | 11 | 2 | 0 |
| PT | 48 | 15 | 13 | 13 | 5 | 0 |
| SR | 22 | 0 | 0 | 0 | 0 | 0 |
| SL | 48 | 6 | 6 | 6 | 5 | 1 |
| SA | 48 | 13 | 12 | 11 | 6 | 1 |
| ST | 48 | 11 | 9 | 9 | 5 | 0 |

All counts use the same 48 new origins per row. The second survivor
came from abrupt closure under shared fees. Seed 4271832459 ended
with 509 agents, 508 of whom had deep paths. Its restricted copies
died after 674 and 872 further steps respectively. No restricted
copy survived in any arm. Both successes are existence examples.

The strongest paired establishment contrast was personal taper
versus personal local. There were ten wins, one loss and 37 ties.
The raw two-sided p of 0.01172 became 0.09375 after correction.
**All eight planned comparisons missed the cutoff.** This includes
all final survival comparisons. In particular there is no evidence
here that tapering improves survival to 72,000 over abrupt closure.

The 384 intact histories covered 3,430,101 ticks, 1,553,991,889
decisions, 8,982,523 births and 17,541,002 storage debits. All
13,824 reporting intervals reconstructed exactly. As in the pilot,
the alternative implementation agreed on 288 rows and the earlier
clock implementation agreed on 144 projected rows. The [origin
audit](origins.py) checked all sixteen archived main-panel hashes
and confirmed that none of the 72 seeds from these two experiments
was among their 2,296 distinct seed values.

[Repeat totals](repeat/totals.csv) · [all outcomes](repeat/origins.csv) ·
[paired tests](repeat/paired.csv) · [raw fingerprints](repeat/records.json)

```bash
g=examples/research/duet/experience/opening/gradual
python3 -BS "$g/audit.py" --repeat
python3 -BS "$g/panel.py" fresh-repeat --repeat
python3 -BS "$g/panel.py" fresh-repeat --repeat --controls
python3 -BS "$g/audit.py" --repeat --raw fresh-repeat
```

With the earlier evidence archive extracted, the optional provenance
check takes the directory containing the earlier 16 panels.

```bash
python3 -BS "$g/origins.py" /path/to/extracted/data
```

## What happened when we changed the rule?

* [Restore rest-only eligibility at the challenge](LOCAL_RESULTS.md).
  The selected local survivor persisted in nine of nine food fields
  after withdrawal. The third-reading substitution or restriction
  to two readings ended in extinction in every field.
* [Use a wider neighborhood](WIDE_RESULTS.md). The share of births
  involving a gatherer declined in all 17 histories reaching the
  challenge and rose again during high risk. No history under that
  rule survived the challenge.
* [Vary the closing date](CUTOFF_RESULTS.md). Restoring rest-only
  eligibility at 16,800 was followed by 165,747 births under that
  rule. The same seed failed at several later closing dates.
