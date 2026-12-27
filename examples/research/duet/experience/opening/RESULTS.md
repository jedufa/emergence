# How often did founders miss the chance to reproduce?

All 256 ordinary worlds with independent random policies produced
adjacent opposite-sex neighbors with enough energy for a birth. Only
110 ever had such a pair resting simultaneously before or on the first
birth. All 110 produced a child. In 145 of the 146 cases with no birth,
we saw an otherwise compatible pair where at least one gathered and
the other either gathered or rested. The energy requirement and spatial
access alone cannot explain this first loss.

We [set the rules in advance](PLAN.md) in commit 30b043d. Allowing
gatherers to reproduce while still paying their normal costs and the
full parent contribution for just the first 2,400 steps increased
survival at 4,800 from **1/256 to 66/256**. At the endpoint mating had
required simultaneous rest again for more than four maximum lifetimes.
The more permissive rule contributed to 300,310 births while active.
After it ended there were **394,510 further births under ordinary
eligibility** in those same 256 worlds combined.

## One origin is one measurement

Each row starts with the same 256 seeds. “One descendant” means at
least one birth involving a nonfounder by step 2,400. “Two” requires
two nonfounders in the same union. Later births and later breeders
are measured in steps 2,401–4,800. The latter requires a child born
during this interval to become a parent in it.

| Allocation | Gather allowed through | First birth | One descendant | Two | Alive at 2,400 | Later births | Later breeders | Alive at 4,800 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Independent | Never | 110 | 36 | 20 | 1 | 1 | 1 | 1 |
| Independent | 512 | 255 | 234 | 199 | 27 | 27 | 27 | 27 |
| Independent | 2,400 | 255 | 234 | 199 | 79 | 76 | 74 | 66 |
| Paired | Never | 186 | 87 | 63 | 19 | 18 | 17 | 17 |
| Paired | 512 | 256 | 245 | 211 | 36 | 35 | 34 | 34 |
| Paired | 2,400 | 256 | 245 | 211 | 93 | 90 | 84 | 77 |

All ten unique opening comparisons passed the three planned endpoints
after the 13-test correction. For independent policies at 2,400, first
birth gained 145 origins and lost zero, birth to two descendants gained
181 and lost two, and survival at 4,800 gained 65 and lost zero with
191 ties (adjusted p = 7.05 × 10⁻¹⁹). The two openings have identical
first-birth histories. Their later difference is descriptive here.

Pairing helped under the ordinary rule with 16 wins, zero losses and
240 ties at 4,800 (adjusted p = 0.000397). Under the openings the
corresponding splits were 26/19/211 and 49/38/169. Both adjusted
p values were 1. This comparison changes the number of distinct
matrices as well as neighboring similarity. No agent was selected by
behavior. Seven actions competed under the native first-maximum tie
rule. Founder identity parity still aligns with founder sex. The
exercise does not demonstrate recognition or cooperation.

## What reproduced and what died?

In the 2,400-step independent opening, 28,103 births had two resting
parents, 153,551 had one resting and one gathering, and 146,759 had
two gatherers. Of 447,069 gathering parents counted with repeats,
413,982 got positive food, 27,641 lost food energy and 5,446 got zero.
The kernel still depleted sites. Every gatherer paid one for the action
plus any memory fee. Every parent needed at least 60 afterward, paid
15, and every newborn received 30. The wrapper verified the balance at
each decision and again at birth. A gain probe expecting a pure food
transition can omit gathering parents who also pay 15. We do not use
those early probes for comparisons.

Of the 65,536 independent ordinary founders, 55,867 met the energy
death condition, 5,177 met health without energy death, and 4,492
reached the age limit without either. Sixty-four met multiple conditions.
The corresponding counts with either opening were 56,346, 5,088 and
4,102 with 72 overlaps. No founder outlived step 512.

Two descriptive cuts help locate the next loss.

* Of 146 independent origins with **no** ordinary birth, 145 produced
  a child in the longer opening, 104 had two descendants reproduce
  together and 29 survived at 4,800.
* Of the 255 origins with a birth in that opening, 129 had none from
  two resting parents by closure. Just two were alive at closure and
  neither reproduced afterward. All 66 survivors came from the other
  126 origins. Longer-lived and larger populations have more chances
  to exhibit both behaviors. This is a retrospective association.

The outcome changed under a mating intervention. It does not isolate
a single behavioral mechanism, prove memory use or establish that a
longer permissive period always works. The [longer test](LONG_PLAN.md)
starts with fresh origins. The [local rule](LOCAL_PLAN.md) removes the
scheduled change in mating eligibility altogether.

## Reproduce the screen

From the repository root on little-endian Linux, with Python 3.10+ and
g++ supporting C++20 and the alternate build flags.

```bash
o=examples/research/duet/experience/opening
mkdir screen
python3 -BS "$o/run.py" screen/panel.csv --jobs 2
python3 -BS "$o/run.py" screen --checks --jobs 2
python3 -BS "$o/analyze.py" screen
python3 -BS "$o/analyze.py" screen --verify
```

The last command alone verifies the exported records using the standard
library. It recreates the origin, total, conditional and effect tables.
Each 512 versus 2,400 opening agreed byte for byte on the first 512
ticks' lifecycle stream and terminal native and living memory records.
The bundle stores SHA-256 digests of these prefixes. At eight fixed
seed indices, all 16 ordinary histories agreed on common counters with
the unmodified kernel, and all 48 histories agreed with a separate
implementation of eligibility. Compilation edits disposable copies.
