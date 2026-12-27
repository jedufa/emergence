# Four of 128 paid populations survived the seven-step task

**Three used the seventh sign in the specific way we predicted.**
They survived replacing either neighboring sign separately and died
when we replaced the seventh sign instead. A fourth survived only
when every sign was intact. All four [planned comparisons](PLAN.md)
missed their thresholds. The data support these individual examples.
The overall survival advantage and the comparison with neighboring
ages remain uncertain.

Each pair started with the same seed. Agents had a prepared foraging
policy, clock, predictive site signal and initially empty additional
memory. The supplied growth operation can move an existing output
to a later position. Both arms paid personally throughout. The
maximum widths were 12 and six. [Earlier results](../RESULTS.md)
used separate seeds and did not enter the tests.

All 256 histories reached the risk increase at 57,600. We retained
each population and its actual memory. In three separate copies of
the wider arm, scoring replaced just the specified sign with a
separately keyed fair sign during the challenge. Real observations
still updated memory. Survival required a living population at 72,000.

| [Paired contrast](data/tests.csv) | Wins | Losses | Both alive | Both dead | Exact p | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intact vs cap six | 4 | 0 | 0 | 124 | 0.125 | 0.5 |
| Intact vs replace 7 | 4 | 0 | 0 | 124 | 0.125 | 0.5 |
| Replace 6 vs replace 7 | 3 | 0 | 0 | 125 | 0.25 | 1 |
| Replace 8 vs replace 7 | 3 | 0 | 0 | 125 | 0.25 | 1 |

The two-sided sign tests drop ties and adjust for four comparisons.
The [full pattern table](data/patterns.csv) includes every seed.
The [window summaries](data/summary.csv) count 3,631,193,696 price
assessments during development at cap 12 and 46,907,275 energy
payments. At cap six the counts were 3,631,276,247 and 44,207,367.
The cap-six arm produced zero differences in all paired sign probes.

## An exploratory forecast

At the switch 34 of 128 wider populations had any path at least seven
positions deep. In the last 7,200 mild steps the net effect of a
positive seventh sign on gathering was positive for 26 populations,
negative for 35 and zero for 67. The average was +0.227 percentage
points, giving each population equal weight.

The four highest responses belonged to the four intact survivors.
Here are the first five in descending order. Each cell under a
challenge gives the number of high-risk steps completed. All cases
that reached 14,400 had survivors. Depth counts agents at the switch.

| Seed | Depth ≥7 | Signed response | Intact | Replace 6 | Replace 7 | Replace 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3840484378 | 509/512 | +16.56% | 14,400 | 14,400 | 917 | 14,400 |
| 3841724250 | 458/512 | +6.68% | 14,400 | 14,400 | 681 | 14,400 |
| 3841433655 | 172/512 | +3.36% | 14,400 | 14,400 | 676 | 14,400 |
| 3841453028 | 155/504 | +1.69% | 14,400 | 2,639 | 677 | 4,204 |
| 3840329394 | 194/512 | +1.39% | 1,370 | 1,506 | 665 | 1,991 |

We noticed the ordering after inspecting outcomes. The
[next plan](../forecast/PLAN.md) fixes a 1.5 percentage point threshold
for fresh histories. An association would leave the cause open.

## Reproduce and inspect the evidence

Run from the repository root. The first command checks the retained
observations with the Python standard library. The second runs the
four regression tests. The last compiles the original driver with
g++ on little-endian Linux, generates a fresh panel in a new directory
and compares all its rows with the retained [case digests](data/origins.csv).
To include the earlier archive in the seed check add the option
`--archive /path/to/extracted/data`.

```bash
d=examples/research/duet/experience/headroom/from_birth/repeat
python3 -BS "$d/panel.py"
python3 -BS -m unittest examples.research.duet.experience.headroom.from_birth.repeat.test_panel
python3 -BS "$d/panel.py" --run --jobs 7 --raw new-paid-repeat
```

All 8,704 main windows were saved, in eight tables of 16 pairs.
[Eight cases in the alternate build](data/controls.csv) matched the main
cases byte for byte. All eight were failures on the intact challenge.
The control run checks those cases only. The keys were checked against
7,415 identifiers including earlier archived panels before data collection.
