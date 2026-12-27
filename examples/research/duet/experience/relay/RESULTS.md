# Longer paths were easier to build. A blank addition also worked.

We compared both mutation rules in the [fresh design](REPLICATION.md)
at 1d798af. That revision fixed the new seeds and tests before the first
run. The [earlier pilot](README.md) is excluded. Each of the 64 fresh
origins reached 57,600 in both conditions. All had a prepared energy
policy and one blank extra unit. No founder had a link. The environment
provided a sign that could predict spoilage at its site seven ticks later.
Only the relay rule supplied a link when a new unit appeared.

## Six comparisons

The first three rows compare relay with blank. The others restrict the
relay arm only at the shock. The two continuous metrics are means across
all origins. Their exact tests compare the signs of individual paired
differences. P values include Bonferroni adjustment across six tests.

| Measure | First | Second | Wins | Losses | Ties | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Alive at 72,000 | 5 | 1 | 5 | 1 | 58 | 1 |
| Fraction at depth seven or more | 0.16664 | 0.03653 | 45 | 8 | 11 | 0.00000142 |
| Signed choice response | 0.00923 | 0.00185 | 38 | 22 | 4 | 0.3114 |
| Intact vs repeat six | 5 | 0 | 5 | 0 | 59 | 0.375 |
| Intact vs zero six | 5 | 0 | 5 | 0 | 59 | 0.375 |
| Intact vs substitute seventh | 5 | 0 | 5 | 0 | 59 | 0.375 |

**Only the depth comparison passed.** The added connection made long
paths more common. This study does not demonstrate a survival advantage
from that change or meet the three-part population criterion for useful
history. The pilot and fresh samples are small for these rare outcomes.
The five intact relay survivors had seeds 3560121325, 3560151648,
3560545847, 3561425214 and 3561667798. Three also survived eighth-sign
replacement. One other world survived that replacement alone.

## A seven-tick response without the supplied links

At index 14, seed 3560424555, **blank additions** reached 72,000 with
497 living agents. At 57,600 there were 508 agents, including 484 with
a path of depth seven or more. At the endpoint all 497 had such a path.
Repeating the sixth sign led to extinction at 58,564. Zeroing earlier
state led to extinction at 58,298. Replacing only the seventh sign led
to extinction at 58,444. Eighth replacement ended with 512 alive.

The last intact window already contained 92,502 eligible decision probes.
In 34,257 only the safe sign led to gathering, in 187 only the other sign
did. These are policy tests that include agents that moved.

We chose this single success after inspection. [The replay](readout.py)
simulates only the intact path, verifies its 28 measurements and takes
the next pre-action snapshot on private storage. For each of the 469
survivors with at least twelve inputs, set the other eleven signs in all
2,048 possible ways and compare the two remaining signs. This enumerates
all 4,096 histories. Native features, site and action key stay fixed.
Every factual history reconstructed the working state exactly.

| Input age | Choices changed of 960,512 | Gather only on positive | Gather only on negative |
| ---: | ---: | ---: | ---: |
| 1 | 174,345 | 50,766 | 73,718 |
| 2 | 145,842 | 34,442 | 82,306 |
| 3 | 239,424 | 171,506 | 27,634 |
| 4 | 204,558 | 40,113 | 134,611 |
| 5 | 234,739 | 54,177 | 133,955 |
| 6 | 132,587 | 55,320 | 55,764 |
| **7** | **386,261** | **351,088** | **1,452** |
| 8 | 103,997 | 44,864 | 43,828 |
| 9 | 38,484 | 7,559 | 23,405 |
| 10 | 6,790 | 1,799 | 3,415 |
| 11 | 388 | 42 | 296 |
| 12 | 40 | 0 | 36 |

The largest aggregate influence was at seven. All 469 eligible agents
changed some choice when this sign changed. Other inputs also mattered.
The intervention is exhaustive for those fixed states. The constructed
histories need not be physically reachable. These are neither independent
replications nor an estimate of prediction accuracy. There was no
corresponding population test for the blank survivor alone.

```bash
python3 examples/research/duet/experience/relay/readout.py new-readout > summary.csv
```

This standalone command requires Python 3.10+ and C++20 g++. It starts
with one blank unit and a supplied energy policy. The [native-row
case](../bias/RESULTS.md) starts at zero added loci and uses a different
sensor.
