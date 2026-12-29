# The extra comparison did not consistently interfere

[Prediction](../../minority.md) · [All 256 outcomes](copies.csv) · [Paired checks](audit.json) · [Two-build replay](replay.csv)

In 1169510073, two of 512 organisms began the challenge with a second
qualifying output. In the two previously observed placements, restoring
that output on top of the original comparison caused extinction. In
30 additional placements, the direction **reversed**. Adding the extra
output rescued four populations and lost one compared with keeping
only the narrow form. The predicted excess of losses failed. All
placements share one development and a translated field.

| Private contribution at scoring | Original alive | Shifted by 16 alive | Other placements occupied out of 30 |
| --- | ---: | ---: | ---: |
| Intact | 512 | 501 | 30 |
| Intact minus extras | 484 | 512 | 29 |
| Narrow | 512 | 445 | 25 |
| Wide | 0 | 0 | 28 |
| Narrow plus extras in original carriers | 512 | 512 | 28 |
| Narrow plus extras after birth | 505 | 445 | 26 |
| Narrow plus extras for gather and rest | 512 | 512 | 28 |
| Narrow plus extras for other actions | 512 | 0 | 29 |

In both exposed placements the first action change under wide scoring
came from an original organism at offset 26, counting from zero. The
first birth of another qualifying carrier came at 16 in the original
layout and at 339 in the shifted one. In the latter, adding extra scores
only in newborns caused no divergence because no qualifying carrier was
born along that trajectory. The two originals alone did not reproduce
either collapse. The response depended on how the perturbation changed
later events. Neither early carriers nor later births can be assumed to
act independently.

## Correction

The [retained invalid run](invalid/receipt.json) at d4247f1 had 32
invalid gather/rest rows. A class member with the same name hid an
unscoped C++ enum. This produced no score changes in the intended
intervention. Both builds agreed on that error. After switching to a
scoped enum and checking each action partition, we ran **all** copies
again. All 224 unaffected rows matched including both frame hashes.
Every corrected gather/rest copy changed scores and actions. Use only
the top-level [receipt](receipt.json) and tables. The invalid tables
are retained to allow a direct comparison.

From the repository root, run `python3 -BS -m examples.research.duet.d4.minority`
with the [restored expansion](../expansion/README.md) directory and a
new external directory. The original and shifted placements run on
both builds. The other placements run on the primary build.
