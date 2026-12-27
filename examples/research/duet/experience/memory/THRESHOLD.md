# An alternative allowed to evolve without access to the prior level

Ablating trained memory leaves the rest of the policy adapted to an
unavailable signal. Here the alternative had all 57,600 ticks to adapt
to its own limitations. Of 96 starts, **96** sources
lived to the final checkpoint and **0** survived transfer,
versus **78** ranked transfers. Same 96 origins as the [known reference](../independent/RESULTS.md).
The [follow-up protocol](THRESHOLD_PLAN.md) was committed at 834104f.

The comparison grants the alternative an explicit reference of 60 and
two independently mutable offsets. With a nonzero signed input each unit
can shift its decision boundary in steps of eight. Each of its seven motor
effects evolves. Four internal links are silent. All inputs to the added
circuit come from the agent's most recent ending balance. Native policy
features are unchanged. Both sources and hosts keep mutation on, require
60 to reproduce and begin with 30 units even in founders.

| Model | Training ticks | Sources | Hosts at 1,800 | Hosts at 7,200 | Late breeders per origin |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ranked | 14,400 | 96 | 10 | 8 | 490.1 |
| Threshold | 14,400 | 96 | 0 | 0 | 0.0 |
| Ranked | 57,600 | 96 | 78 | 78 | 6,099.6 |
| Threshold | 57,600 | 96 | 4 | 0 | 0.3 |

The per-origin breeder measure counts children born and reproducing in
the final 5,400 host ticks. A living source is not enough to establish
that the policy can cope with higher risk.

## All seven comparisons

Ranked minus threshold, using 20,000 paired origin resamples and one
family of seven. Survival differences are in percentage points.

| Paired effect | Mean | Family interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| early source survival | 0.00 pp | 0.00 to 0.00 | 0 / 96 / 0 |
| early host survival | 8.33 pp | 2.08 to 16.67 | 8 / 88 / 0 |
| early host breeders | 490.1 | 96.8 to 996.8 | 10 / 86 / 0 |
| late source survival | 0.00 pp | 0.00 to 0.00 | 0 / 96 / 0 |
| late host survival | 81.25 pp | 69.79 to 91.67 | 78 / 18 / 0 |
| late host breeders | 6,099.3 | 5,251.6 to 6,882.6 | 78 / 17 / 1 |
| Change in survival gap, late vs early | 72.92 pp | 60.42 to 84.38 | 70 / 26 / 0 |

These results compare two chosen representations. They do not prove that
every possible policy using only current information would fail.
