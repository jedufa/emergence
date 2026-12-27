# Third balance and survival in 1,024 new S2400 worlds

**Ten populations survived intact. Neither private restriction left
a survivor.** Replacing just the third-most-recent balance with the
second during action scoring was enough to lose all ten. The
[predeclared tests](PLAN.md) passed after the four-test correction,
including both pre-challenge forecasts. Survival remained rare.

## Survival

Each world began with 256 random policies and no additional memory.
Gatherers could become parents through step 2,400. Then both parents
had to rest. Charges for memory were redistributed through step 57,600.
After that, agents paid their own bills and food risk rose. At least
one agent had to be alive at step 72,000. We carried the world forward
without resetting its population, clock, mutations or resources.

Of [all 1,024 starts](data/origins.csv), 269 remained alive at step
2,400, 210 at 4,800 and 209 at 57,600. From there, 10 survived intact
(4.78% of entrants, 0.98% of starts). Each copy began at the same
boundary and changed only how past balances entered scoring. The
815 earlier failures remain in both comparisons.

| Restriction | Intact only | Copy only | Both | Neither | Two-sided p | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Keep two readings, pad older dates with the second | 10 | 0 | 0 | 1,014 | 0.001953125 | 0.0078125 |
| Replace only the third with the second | 10 | 0 | 0 | 1,014 | 0.001953125 | 0.0078125 |

The [paired sign tests](data/tests.csv) use the same ten discordant
origins. In the [earlier repeats](../REPLICATION.md) seven discordances
per test gave adjusted p = 0.0625. We kept those panels separate.
Here, [the restrictions](data/branches.csv) changed at least one action
score vector in 93 and 91 entrants respectively, including every
intact survivor. A score change can leave the chosen action unchanged.

This is evidence that access to the third reading mattered for survival
under **this** rule and risk increase. The design leaves open which
particular circuits mattered and whether the same result holds under
other mating, pricing or food rules.

## Forecasts using only the 209 entrants

The carrier flag required at least one third of living agents to have
a specified oriented output at 57,600. The response flag required at
least 25% signed excess favoring gathering after a gain over the last
7,200 mild steps. Both thresholds were fixed before this run.

| Positive flag | Hit | Miss | False alarm | Correct rejection | Adjusted one-sided Fisher p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Carrier fraction | 9 | 1 | 2 | 197 | 1.238 × 10⁻¹² |
| Signed response | 7 | 3 | 1 | 198 | 1.214 × 10⁻⁹ |

Both [forecasts](data/prediction.csv) missed survivor **3951426080**
with 155 carriers among 512 agents and a 13.55% response. Both flagged
**3958944355**, which died despite 306 carriers among 512 and a 39.06%
response. Raising or lowering either threshold cannot sort this pair
correctly. Response also missed 3955238573 and 3956994454. Carrier
fraction also flagged failed origin 3959701033. The [error list](data/errors.csv)
retains each prediction separately.

Carrier fraction [ranked](data/ranks.csv) the survivor higher in
1,983 of 1,990 survivor/failure pairs with one tie. Signed response did
so in 1,986 with no ties. These comparisons repeatedly use the same
ten survivors and 199 failures. They establish neither a superior
forecast nor a causal role for the measured pattern.

## What one history looked like

For illustration after analysis, index 9 (3950087342) was the first
survivor in assigned order. Its first added unit appeared at step 57.
That newborn, UID 266, appeared in the pedigree of all 450 final
agents. The first newborn with a path reaching three readings appeared
at 8,836 and died childless ten steps later. Pedigree alone cannot tell
us which weights reached the end.

At step 57,616 a sampled agent with balances 48, 53, 53 from oldest to
latest gathered and received six units before the action cost. Both
scoring restrictions would have yielded rest on that same decision.
Across the full challenge the two-reading copy died after 823 steps
and the third-only copy after 649. The intact world reached 213,695
births. The first assigned world died at step 1,066
after 62 births.

## Audit

The [replay guide](REPLAY.md) covers individual histories, the whole
panel and the offline checks. The 1,024 keys were distinct from the
2,648 earlier keys checked. All 16 unmodified control runs matched.
The [record hashes](data/records.json) cover 36,864 reporting rows,
including deterministic rows after extinction. Across 219 [living
boundary frames](data/states.csv), we checked 111,815 agent records
against their actual history and classified the graphs in both
directions. The independent analysis matched all original forecast
tables byte for byte.

For the two illustrative replays, run these individually from the
repository root. Two simultaneous compiler processes were killed during
the first replay attempts, before either history started. Running them
in sequence worked. Index 0 matched the panel. At index 9 both builds
matched each other on the four files, including all 29 state and event
boundaries. These replays add no samples.

```bash
g=examples/research/duet/experience/origin_link/independent
python3 -BS "$g/replay.py" --index 0
python3 -BS "$g/replay.py" --index 9 --out single
python3 -BS "$g/replay.py" --index 9 --alternate --out alternate
diff -rq single alternate
(cd single && sha256sum -c -) < "$g/illustration.sha256"
```
