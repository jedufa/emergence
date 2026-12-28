# The third observation mattered more than a single way of reading it

The [decision reconstruction](../paths/witness/README.md) shows that
a row isolating the third harvest can change an individual choice.
Does the whole population rely on that kind of direct vote? We tested
all six three-phase survivors from their original frozen boundaries.

For each choice, we reconstructed the hidden values twice using the
actual history and the private history with the third harvest replaced
by the latest. We used one version of each row only at the final motor
vote. All real updates and interactions within each history continued.
We classified each new individual from its own circuit at birth.

An isolated row has a nonzero linear coefficient on the third previous
harvest and zero on every other harvest and energy reading. Other rows
include mixed calculations and rows unaffected by substitution.
Classification uses unit responses from rest and precedes any clipping
in real histories. Substituting votes leaves indirect routes through
other rows intact. See the [protocol](PROTOCOL.md).

| Which direct votes used substituted history | Populations surviving | Terminal counts in seed order |
| --- | ---: | --- |
| None | 6/6 | 512, 503, 512, 512, 512, 512 |
| Isolated rows | 6/6 | 512, 512, 512, 512, 512, 512 |
| Other rows | 4/6 | 512, 0, 381, 414, 512, 0 |
| Both groups | 0/6 | 0, 0, 0, 0, 0, 0 |

For 2815932153 and 2816761853, preserving only the isolated rows'
factual votes was insufficient. In the other four populations, either
group of direct votes could take the intervention alone and still leave
survivors. This includes 2816363597, the origin of the three-stage
delay example. Every full substitution caused extinction by challenge
step 1,351. The data support alternative ways to use the same
observation in these selected populations. They cannot establish
that an isolated row is dispensable during development or as an
intermediate value for another row.

The [24 branches](data/main.csv) include two controls per origin.
Using all factual or all substituted votes reproduced every original
counter and both state digests. Both builds agreed on the first
survivor and on the source of the illustrated agent. See the
[summary](data/summary.csv) and [alternate records](data/alt.csv).
Mask 5 changes isolated votes, 6 changes other votes, 7 changes
all votes and 8 changes none.

```bash
python3 -BS analyze.py
python3 -BS study.py /tmp/duet-votes --jobs 4
python3 -BS study.py /tmp/duet-votes --mode alt --jobs 2
python3 -BS analyze.py --data /tmp/duet-votes --record
cmp data/main.csv /tmp/duet-votes/main.csv
```
