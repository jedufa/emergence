# Changing the interval caused extinction in one population and failed to rescue the other

Rank 8 survived in **all nine** intact continuations. Replacing the
older one-step comparison C−B with the two-step comparison C−A at
the relevant outputs caused extinction in all nine, within 856–1,126
challenge ticks. Rank 7 already failed in all nine fields. Giving
its C−A outputs the shorter interval changed the scores in every field
and **rescued none**. In the longest attempt the population lasted
2,628 ticks of the required 14,400.

We selected these populations **because** the one-third forecast
raised a false alarm at rank 7 and missed rank 8. The same errors
persisted across [eight other fields](FIELD_RESULTS.md). The
[protocol](EXCHANGE.md) reused the original fields and those eight
keys. No new origins enter the comparison. Changing the interval in
rank 7 was insufficient. Failure after removing the shorter interval in
rank 8 shows that its use contributed to survival in that population.
Other features of the two populations differ. These results cannot
determine a general ranking of the calculations or validate a new cutoff.

## What was exchanged

A is the newest end-of-tick balance, followed by B and C. At tick 57,600,
each current agent's memory units were classified by their unclipped
response to an input pulse, oriented by the sign of their rest minus
gather motor weight. Newborns were classified in the same way. These
are numbers of agents with at least one unit of each class. The classes
can overlap.

| Rank | Origin | Living | C−B | A−2B+C | C−A | Any of the three |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 4082144908 | 512 | 9 | 1 | 192 | 200 |
| 8 | 4081451447 | 512 | 138 | 0 | 0 | 138 |

The two substitutions ran on separate copies. From the first challenge
decision, whenever at least three readings were available, we evaluated
the actual clipped circuit on a modified history.

* **C−A → C−B** substituted B for A when scoring C−A outputs.
* **C−B → C−A** substituted A for B when scoring C−B outputs.

Each substitution took the entire seven-action contribution of the
selected units from the alternative evaluation. Every other output kept
its factual contribution. The stored readings, live states and genes
were untouched by the substitution. Subsequent choices still affected
the world. The names describe the linear coefficients. Clipping can
matter, and neither substitution is a heritable genome edit.

## Every field and continuation

The first row of each table is the previously studied original field.
The other rows reuse eight common field keys. Score counts are numbers
of decisions where at least one memory score changed. A score change
may leave the winning action unchanged. Intact histories have no
substitution and zero altered scores.

### Rank 7

Every continuation ended with zero agents. The first three numeric
columns after the key give ticks to extinction from 57,600. The final
two give changed scores for the corresponding interventions.

| Food key | Intact ticks | C−A → C−B ticks | C−B → C−A ticks | C−A → C−B changes | C−B → C−A changes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4082144908 | 1,163 | 1,347 | 1,280 | 8,554 | 244 |
| 4060000011 | 1,018 | 1,629 | 899 | 11,049 | 1,152 |
| 4060010204 | 1,639 | 1,525 | 1,889 | 7,371 | 7,070 |
| 4060020397 | 1,087 | 2,628 | 829 | 12,948 | 529 |
| 4060030590 | 853 | 947 | 904 | 7,273 | 210 |
| 4060040783 | 1,104 | 1,098 | 896 | 6,423 | 341 |
| 4060050976 | 1,014 | 862 | 697 | 6,592 | 50 |
| 4060061169 | 1,047 | 717 | 1,446 | 7,039 | 2,634 |
| 4060071362 | 1,000 | 1,083 | 1,051 | 8,163 | 170 |

Across these nine continuations per treatment, substituting B for A
changed 75,412 of 539,908 exposed decisions. Substituting A for B
changed 12,400 of 71,991. Exposure counts individual decisions with
sufficient history and at least one targeted unit.

### Rank 8

Both intact and C−A → C−B histories reached tick 72,000. Their columns
give the **living census**. All C−B → C−A histories died, so their
column gives ticks to extinction from 57,600.

| Food key | Intact living | C−A → C−B living | C−B → C−A ticks | C−A → C−B changes | C−B → C−A changes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4081451447 | 492 | 512 | 856 | 1,558 | 5,617 |
| 4060000011 | 477 | 490 | 1,039 | 608 | 4,709 |
| 4060010204 | 494 | 510 | 867 | 13,480 | 4,915 |
| 4060020397 | 496 | 466 | 1,126 | 2,523 | 5,956 |
| 4060030590 | 493 | 500 | 894 | 281 | 5,410 |
| 4060040783 | 484 | 512 | 858 | 2,820 | 6,061 |
| 4060050976 | 512 | 512 | 1,072 | 12,333 | 6,187 |
| 4060061169 | 509 | 488 | 903 | 19,632 | 5,778 |
| 4060071362 | 452 | 499 | 1,072 | 6,199 | 5,500 |

Rank 8 had **zero C−A carriers at the switch**. That intervention
still changed 59,434 of 296,555 exposed decisions because later
descendants expressed the target in every field. The other direction
changed 50,133 of 284,408. Totals reflect different agents, trajectories
and times before extinction. No significance tests were planned.

## Controls and reproduction

Both opening digests and complete source state digests matched the
forecast recordings. All 24 mild windows per population and all
18 intact four-window challenges matched the earlier panels. We
recomputed the source counts from archived memory copies using a
separate Python classifier. The alternate C++ build used a second
eligibility implementation, recomputed impulse responses from the
genome and added changed votes directly to the factual scores. It
reproduced the entire 264-row panel byte for byte.

From the repository root set `ROOT` to the extracted data directory
containing `origin_link/forecast`, `filters/fields` and `filters/exchange`.
Tests and verification use only the Python standard library.

```bash
d=examples/research/duet/experience/filters
python3 -BS "$d/test_exchange.py"
python3 -BS "$d/exchange.py" "$ROOT/filters/exchange" --verify
```

To regenerate, keep the first two input directories under a new root
and run the same exchange command without `--verify`, adding `--jobs 2`.
For a full alternate replay against an existing panel, use
`--cross-check --jobs 1`. Both simulation modes require g++ with C++20.

In `panel.csv`, mask 0 denotes intact, 4 selects C−A, 1 selects C−B
and −1 marks source windows. Both substitutions reuse the driver's
`third` label for a restricted scoring branch. The mask specifies the
actual operation. `res/episodes.csv` lists all 54 continuations and
their decision, birth and score counts. In `res/summary.csv` the
original field is separate. The remaining totals cover only the eight
other fields, with `active` counting fields where a score changed.
