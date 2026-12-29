# A change in the geography of risk

**Exploratory CPU discovery · 64 matched founders, 256 worlds.** With
persistent quality, every population that reached the high-risk challenge
survived it. Under the original interleaved hazards every entrant died.
Early failure still dominates. Of 64 founders, 41 entered in at least one
condition and 36 survived in at least one. None were replaced or filtered.

| Ecology | Any births | Alive at 2,400 | Alive at 4,800 | At 57,600 | At 72,000 | Survival, 95% Wilson interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing | 63 | 20 | 18 | 18 | 0 | 0–5.7% |
| Slower recovery | 62 | 10 | 7 | 7 | 0 | 0–5.7% |
| Persistent quality | 64 | 34 | 27 | 27 | 27 | 30.9–54.4% |
| Both | 64 | 27 | 26 | 26 | 26 | 29.5–52.9% |

The [five prespecified contrasts](review.json) use paired exact sign
tests and Bonferroni adjustment. Persistent versus existing had 27 wins
and no losses (adjusted p = 7.45 × 10⁻⁸). Both versus existing and both
versus slower recovery each had 26 wins and no losses (1.49 × 10⁻⁷).
Both versus persistent had nine wins and ten losses (adjusted p = 1).
The two arms without persistence tied on every terminal outcome. The
intervals in the table are descriptive by arm. They do not measure paired
differences or control for multiple comparisons.

The replacement changes both temporal persistence and spatial correlation.
The entrant comparison conditions on a consequence of treatment. It
cannot distinguish adaptation from demographic sorting into favorable
sites. A fixed good site, modest energy reserves and inherited placement
could explain substantial persistence. The second phase changes the
risk threshold, the fee rule and mutation together.

## Behavior offers a caution

Among entrants, the median fraction of decisions on hazardous sites over
the full life of a world was about 2.5% in both persistent arms versus
14.1% in both interleaved arms. Only 0.032% and 0.027% of repeated
harvest events in the two persistent arms were returns after leaving,
as medians of world-level fractions. Individuals commonly ate in the
same place. We have little evidence for active return trips.

In all 53 persistent-quality entrant worlds, gathering on the next
decision was more frequent after a surviving harmful bite than after a
beneficial bite. The combined medians were 75.4% and 25.5%. Yet in 51
of 53 worlds the separate history perturbation more often favored
gathering under a prior balance consistent with a good bite. There is
no logical conflict. The perturbation holds current observations fixed.
The raw rates combine different individuals, stocks, reserves and mating
opportunities, and omit subjects that died. Even a failed harvest can
increase the need for energy. The observations overlap across arms.
These are 36 distinct founders.

The median longest parent path in entering worlds was 967 with persistent
quality and 965.5 with both rules. This measures genealogical depth only.
The median entropy of the seven-action distribution across all worlds was
1.94, 1.99, 1.82 and 1.92 bits in table order. These pooled distributions
mix behavior, turnover and lifetimes. They cannot identify generalists.

## Provenance

[Assignments](../../reservations/discovery/assignments.csv) ·
[All outcomes and state hashes](results.csv) · [Descriptive audit](behavior.json) ·
[Source receipt](receipt.json) · [Elapsed time](elapsed.json)

The pinned model `fe5710f` executed 5,439,308 physical ticks and
2,553,726,557 decisions on eight local workers. Build took 11.42 s,
execution and audit 256.46 s under shared load. No GPU work. Every
assignment retained its own opening evidence and final snapshots.
The published rows contain hashes, not the private binary images.
Rebuild to reconstruct the states.

The v1 raw header `emit` is a labeling error. It counts action 6
(attack attempts). The [reader](../../describe.py) handles this alias.
The [kernel](../../../../../../engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu)
adds scent to occupied sites independently. Attack counts are neither
successful hits nor voluntary communication.

The [alternate build](alt-receipt.json) repeated all 256 worlds under
shared load. The complete rows including all state hashes and the
separate review agreed byte for byte. Execution and audit took
[886.97 seconds](alt-elapsed.json). This is a reproducibility check,
not a performance comparison.

[655 challenge branches](challenge/README.md) ·
[624 individuals](individuals/README.md)
