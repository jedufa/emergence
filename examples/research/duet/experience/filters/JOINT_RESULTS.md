# Two changes together rescued the rank-7 population

Changing either the interval or the companion vote alone gave **zero
survivors across nine fields** for each treatment. Changing the interval
and neutralizing the companion gave **7/9**. Changing the interval and
reversing the companion gave **8/9**, including the population's original
field. There it reached 72,000 with 512 living agents and produced
37,742 births during the challenge.

This is strong evidence for an interaction **in one selected
population**. We applied the changed scoring rule throughout the
challenge, including to descendants. The experiment leaves open
whether mutations could assemble and retain such a combination without
intervention. There are nine field conditions and one origin.

## What changed

We followed the [joint protocol](JOINT.md) after seeing the separate
[interval](EXCHANGE.md) and [companion](VOTE_RESULTS.md) results.
Every continuation started from the same world, seed 4082144908, at
57,600. Every branch used the same original food-field key or one of
the earlier eight alternatives as its matched controls.

At entry, 191 of the 192 agents carrying C−A also carried B−A.
A is the newest balance, B the previous one and C the oldest of
the three. An output is oriented by its rest-minus-gather weight.
Both common expressions decrease when the latest balance rises.
The [static diagnosis](DIAGNOSIS.md) found that all 189 eligible
C−A carriers shifted the memory score toward gathering on a recent
gain in the synthetic contrast.

* The interval change evaluates C−A with A replaced by B at that
  output. In the linear range this isolates C−B, the older loss.
* The companion change targets both B−A and A−B outputs in carriers
  of C−A. Neutralization sets A equal to B for those outputs.
  Reversal negates their actual hidden values for scoring. In
  particular, the common B−A vote becomes a vote in favor of rest
  on a recent gain.
* Membership is determined before either change, from the expressed
  inherited circuit at entry and at each birth. We use actual clipped
  values and require three readings. All other terms and stored
  histories remain intact. Each targeted unit can contribute to
  multiple action scores.

## Matched outcomes

Bold cells show the number alive at 72,000. Other cells give the
absolute tick of extinction. The first three outcome columns preserve
the interval. The last three change it.

| Field | Intact | Neutral | Reverse | Interval only | Interval + neutral | Interval + reverse |
|---|---:|---:|---:|---:|---:|---:|
| 4082144908 (original) | 58763 | 58330 | 58306 | 58947 | 59049 | **512 alive** |
| 4060000011 | 58618 | 58343 | 58777 | 59229 | **466 alive** | **462 alive** |
| 4060010204 | 59239 | 58464 | 58553 | 59125 | 61681 | **468 alive** |
| 4060020397 | 58687 | 58545 | 58556 | 60228 | **512 alive** | **412 alive** |
| 4060030590 | 58453 | 58448 | 58425 | 58547 | **512 alive** | **512 alive** |
| 4060040783 | 58704 | 58364 | 58517 | 58698 | **425 alive** | **486 alive** |
| 4060050976 | 58614 | 58405 | 58438 | 58462 | **475 alive** | 59610 |
| 4060061169 | 58647 | 58483 | 58384 | 58317 | **505 alive** | **512 alive** |
| 4060071362 | 58600 | 58514 | 58348 | 58683 | **512 alive** | **512 alive** |

On six fields both joint treatments survived. On one only neutralization
with the interval change worked, and on two only reversal with the
interval change worked. No single treatment succeeded everywhere.

## Implementation checks

All four overlapping controls in each field reproduced their earlier
measurement rows, including score changes. We verified the opening and
source digests and checked the entry classifications against an
independent analysis of the inherited material. The score routine also
checks, for every exposed decision, that the new seven scores equal
the old ones plus the targeted contributions' changes.

| Intervention | Exposed decisions | Changed score vectors |
|---|---:|---:|
| Intact companion control | 384,503 | 0 |
| Neutral only | 329,717 | 78,665 |
| Reverse only | 375,082 | 92,194 |
| Interval only | 539,908 | 75,412 |
| Interval + neutral | 37,277,557 | 8,832,738 |
| Interval + reverse | 45,299,091 | 11,367,850 |

Exposure requires a C−A unit and, in the first three rows, also a
recent-change companion. No neutralized companion had a residual
nonzero value. The joint branches accumulated many more decisions
because populations lived longer. A changed score vector need not
change the selected action.

## Reproduce

Set `ROOT` to the extracted archive directory containing `origin_link`
and `filters` and run from the repository root. Verification needs
only Python's standard library.

```bash
e=examples/research/duet/experience
python3 -BS "$e/filters/joint.py" "$ROOT/filters/joint" --verify
```

For generation, omit `--verify` and supply a new joint directory
alongside the earlier `vote`, `exchange` and `fields` data. A C++20 g++
compiler builds a disposable variant of `vote.cpp`. Modes 0–2 are the
original companion experiment. Modes 3–5 add the interval change to
each. The verifier rebuilds `res/episodes.csv` and `res/groups.csv`
from `panel.csv` and checks them byte for byte.
