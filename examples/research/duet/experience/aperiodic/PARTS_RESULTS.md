# Matching circuit width preserved opposing preferences

At the selected [transfer origin](TRANSFER_RESULTS.md), two populations
still had substantially different policies when compared at **identical
width distributions** and on the same native scoring background. A
component swap showed that the internal circuit and the weights that
drive actions could interact strongly. Neither component carried both
preference signs through all shuffles.

## Matched by expressed width

Follow the [component plan](PARTS.md) at 30e29ef. Let A refer to one-step
exposure and B to two-step exposure. Positive preference favors gathering
when the earlier of two opposite harvests was the gain. The [standardized
decision inputs](GARDEN.md) use the same prepared native scoring background
and reconstruct memory from scratch for each comparison. The full
counts reproduced the earlier fixed-background assay exactly.

| Controllers | Width 0 | 1 | 2 | 3 | 4 | 5 | 6 | Preference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A, all 512 | 0 | 5 | 80 | 58 | 81 | 119 | 169 | −65.85% |
| B, all 512 | 0 | 12 | 64 | 68 | 76 | 94 | 198 | +50.26% |
| A, retained 466 | 0 | 5 | 64 | 58 | 76 | 94 | 169 | −65.84% |
| B, retained 466 | 0 | 5 | 64 | 58 | 76 | 94 | 169 | +49.86% |

At equal width, changing the earlier gain while holding the more recent
one fixed altered at least one internal sign in 54.6% of A comparisons
and 69.4% of B comparisons. Changing the more recent gain while holding
the earlier one fixed altered signs in 95.4% of A and 77.6% of B. These
are upper bounds on what could influence decisions through the circuit.
Even in B, changes to the recent gain more often reached an internal sign.
The preference for the earlier gain in B therefore cannot be inferred
from which reading reaches the most states.

## Which part moved the preference?

Within each width, independently shuffle who supplies the action weights.
The first letter names the population providing the internal units and
connections. The second names the population supplying the output weights.
Even AA and BB break the original coupling between units and readouts.

| Shuffle | AA | AB | BA | BB |
| --- | ---: | ---: | ---: | ---: |
| 1 | −68.10% | +3.00% | +63.81% | +42.53% |
| 2 | −65.34% | +3.76% | +62.45% | +42.67% |
| 3 | −65.63% | −0.11% | +61.09% | +42.85% |
| 4 | −66.95% | +1.22% | +61.87% | +41.24% |

B internal circuits favored the earlier gain under both sources of output
weights. A internal circuits retained their recent-gain preference with
A output weights, but the B output weights reduced this preference to
near zero or reversed it slightly. Output weights themselves therefore
had different effects depending on which circuit was present.

Across the four assignments, averaging over motor backgrounds gave a
hidden-circuit contrast of +83.4 to +85.7 percentage points. Averaging
over internal backgrounds gave an output contrast of +23.6 to +24.9
points. The interaction ranged from −92.4 to −83.8 points. These are
contrasts among distinct mixed combinations. They do not measure shares
of inherited performance. A given coordinate can have a different role
in a different genome. No mixed circuit was tested for survival. This
remains one selected origin, without an estimate of prevalence.

## Reproduction

The first compilation exposed a name collision with an existing C++
counter type. Renaming this private tally preceded all measurements.
The [runner](parts.py) checks full action counts against the earlier assay,
common widths and invariance of the hidden sign counts when only the
readout is shuffled.

```bash
a=examples/research/duet/experience/aperiodic
python3 "$a/parts.py" parts.csv > parts.json
python3 "$a/parts.py" parts.csv --check > checked-parts.json
```
