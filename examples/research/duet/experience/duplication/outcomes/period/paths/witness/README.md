# One evolved three-tick delay changed an actual choice

Agent **142840** of origin **2816363597** was 280 steps old at decision
50,415. Its last six completed harvests were 2, 0, 0, 1, 0, 0 in time
order. It had gathered one unit three steps earlier. Its last five
energy readings all equaled 196.

We decoded the two physical strands of the agent at this decision.
The first row took signed harvest directly. The second row negated
the preceding value of the first. The third row copied the preceding
value of the second. None of these rows took an energy input. The
agent had a fourth row, but the first three formed the delay.

| Last completed tick | First row | Second row | Third row |
| --- | ---: | ---: | ---: |
| Three steps ago | 1 | 0 | 0 |
| Two steps ago | 0 | −1 | 0 |
| One step ago | 0 | 0 | −1 |

A negative third row contributed −576 to rest and zero to gather.
This follows from its inherited rest coefficient of +6, the negative
state sign and a gain of 96. The competing action scores were retained.

| Scoring history | Rest | Gather | Gather minus rest | Winning action |
| --- | ---: | ---: | ---: | --- |
| Real harvest three ticks back | 16 | 413 | +397 | Gather |
| Replace that harvest with the latest zero | 592 | 413 | −179 | Rest |

This was a private replay at one actual decision. Energy, other
observations, site and native scores were held fixed. The substitution
need not be a physically realizable history. It proves an effect on
the winner. It cannot alone establish that this specific row was
necessary for survival.

## Other solutions

The [eight decisions](data/decisions.csv) include a two-phase example,
all six intact three-phase survivors and the only four-phase survivor.
In the four-phase example, agent 146847 had a contributing row with
the negative sum of the four most recent harvests. All four contributed
to that row. The three-phase examples included sums, differences and a
combination of energy and harvest. One replacement changed rest to
gather. The others changed gather to rest.

These examples were selected as the first eligible sampled gather/rest
switches late in development, not as typical agents. All eight were
already present on the first sampled tick of that window. We chose the
clean three-stage example for illustration after decoding the eight.
[All strand records](data/main.csv) and [38 row decompositions](data/units.csv)
are retained. In the latter, coefficients are newest first and row
indices start at zero. Coefficients describe unit responses. The replay
uses actual integer clipping.

Both builds reproduced every full source record and path census. The
Python check recomputes both hidden-state vectors and all fourteen
adjustments from physical alleles, then adds the captured native scores
to check both winners. A missing standard header in a preliminary build
was corrected before simulation. See the [selection protocol](PROTOCOL.md).

```bash
python3 -BS analyze.py
python3 -BS study.py /tmp/duet-witness --jobs 4
python3 -BS study.py /tmp/duet-witness --mode alt --jobs 4
python3 -BS analyze.py --data /tmp/duet-witness --record
cmp data/main.csv /tmp/duet-witness/main.csv
```
