# The useful reading moved with the habitat

We replayed the first eight populations reaching the challenge in the
[signed intake study](../README.md). Seven survived their original
two-phase challenge. We included the eighth, which died. No new
developmental histories were selected by this timing result.

| Risk at each site | Normal scoring | Put third harvest in second position | Put fourth harvest in second position |
| --- | ---: | ---: | ---: |
| Newly drawn every tick | 0/8 | 0/8 | 0/8 |
| Two alternating streams | 7/8 | 0/8 | 7/8 |
| Three alternating streams | 0/8 | 7/8 | 0/8 |
| Four alternating streams | 0/8 | 0/8 | 8/8 |

The controller always received only the outcome of that individual's
own harvest and its energy. In the two artificial scoring arms we
reconstructed its state privately, substituting one earlier intake
from age four onward. The live updates retained the real observations.
Each of the 96 branches continued ordinary reproduction and the same
fees for up to 14,400 ticks with mutation disabled.

At a fixed site, two and four ticks ago can both refer to the current
stream in the two-phase environment. Only three ticks ago matches in
the three-phase environment among these positions. This temporal
pattern recurred across the selected origins. The population that
died in its original challenge, 2936023911, survived for the full
duration with four phases and fourth-to-second substitution.

The result supports a role for the timing of **personal** outcomes.
The diagnostic can bring older information to a controller that has
no way to retain or route it itself. We chose the substitutions.
There was no demonstration of spontaneous adaptation to a new period.
Changing the number of phases also changes the realized food sequence
and the duration of a block in ticks. The independent-tick control
uses a different random address. These comparisons do not estimate
population frequencies or rank the fitness of alternative genomes.

See the [protocol](PROTOCOL.md), [main branches](data/main.csv),
[alternate checks](data/alt.csv) and [totals](data/summary.csv).
Every original discovery record was reproduced with all digests, then
the ordinary two-phase branch was compared again with the same record.
The first two entrants repeated exactly in the alternate CPU build.
In the CSVs phase zero is the independent-tick control and lag two
means unchanged scoring. The first command checks the public tables.

```bash
python3 -BS study.py
python3 -BS study.py --mode both --data /tmp/duet-food-schedule
cmp data/main.csv /tmp/duet-food-schedule/main.csv
cmp data/alt.csv /tmp/duet-food-schedule/alt.csv
```
