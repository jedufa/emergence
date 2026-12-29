# Exact W32 choices from historical states

The [minimum proof](MINIMUM.md) concerns 824 individuals from 107 origins
whose two histories can lead to different future choices. In the tested
family of memory readings, 674 require one quantity, 137 require two and
13 require three. These bounds describe the winning actions at completed
offers on this probe. They say nothing about awareness, learning or survival.

## Rebuild and search

Run from the root with Python 3.10+ and g++ supporting C++20. A full rebuild
can take several minutes. Only the JSON record goes to standard output.
The shell variable below points to an external working directory.

```sh
work=$(mktemp -d)
retrospect() { python3 -BS -m examples.research.duet.eimf retrospect "$@"; }
retrospect w32 --catalog > "$work/catalog.json"
retrospect --verify "$work/catalog.json" w32 --catalog
retrospect minimum "$work/catalog.json" > "$work/minimum.json"
retrospect --verify "$work/minimum.json" minimum "$work/catalog.json"
retrospect find "$work/catalog.json" --residual --dimension 1 --limit 65
retrospect find "$work/catalog.json" --case 1781115216 170544
```

Omit `--catalog` for the summary. The full command always discovers the
positive cases afresh. A catalog lookup checks the versioned EIMF envelope,
the source identifiers and the reviewed canonical catalog digest. It does
not trust summary text. Inspect the complete formula and its initial states
on any hit. A search outside this catalog says nothing about an organism's
abilities. Use `--native` on a prepared research checkout to additionally
check raw updates and scores against the temporary historical CPU actor.
The dense observer is the standalone default. Neither mode runs CUDA.

## How to read the reconstruction

1. [Archive](archive.py) verifies both original censuses and every roster
   shard, including member order, strands and capture evidence. The 512
   origin assignments include 384 losses before the snapshot. Do not remove
   them from the origin denominator. The 128 populated origins contain
   18,620 level-family and 15,595 order-family members.
2. [Observer](probe.cpp) reconstructs informative and opposite histories,
   with the actual scheduled delays after offers 28 and 48. It verifies
   each person's archived measurements. The complete gap ledger also
   records delay sensitivity, individual feedback edits and matched futures.
   The search starts with identical future offers. If the two choices agree,
   the next payment must be legal for that action. It tracks raw state pairs,
   then [projection](projection.inc) and [interval closure](partition.inc)
   for expensive cases. An open search cannot count as a negative.
3. [Selector](discover.py) reads all 68,430 pairs. It finds 1,443 splitting
   pairs across 824 individuals, including 543 that can differ on the very
   next offer. The remaining 66,987 pairs close with identical states,
   a fixed winner, an invariant projection, an exhaustive graph or an
   inductive enclosure. A controller can contribute zero, one or two splits.
   There are no scheduled neutral gaps inside a tested continuation.
4. [Scalar baseline](machines.cpp) substitutes provable row identities,
   includes delayed readout of a row without sensory input and tests
   whether each winner is determined for every reachable scalar state.
   It accepts 584 direct rows and 25 delayed values. The [independent
   Python reader](scalar.py) reconstructs both schedules, interval votes,
   all reached scalar values and their partitions. It checks both original
   splitting distances. Their minimal numbers of distinct future behaviours
   range from 17 to 390. A zero distance in that matrix denotes equivalence.
5. [Second pass](reduction.py) and [witness search](witness.cpp) operate
   only on the remaining 215. The [proof notes](REDUCTION.md) describe
   the 803 counterexamples, 29 widths left open at that stage and exact domain.
6. [Final pass](minimum.py) closes all 29. The original catalog retains
   its previous descriptions for reproducibility. Use the minimum receipt
   to read the revised widths and proof methods.
   Every reported separating continuation is replayed with the original
   Python observer and the reduced formula, comparing choices and updates.
6. Group only equal serialized formulas. The resulting 469 records include
   117 shared by at least two individuals. The same calculation can start
   at different values. Conversely, different formulas can implement the
   same behaviour. These are counts of descriptions, not lineages or
   evolutionary innovations.

A `splits` entry contains a shortest path for each divergent gap. A digit
0–3 selects a cue pair. Between digits, a minus, dot or plus denotes a
payment of 12, 48 or 84. Each action pair lists informative first. The
last digit has no payment because that offer already separates the two.
This convention differs from the paired counterexample notation in the
[proof notes](REDUCTION.md).

For the first 609, each input x updates z to clip(diagonal × z + bias[x]).
The alphabet and bias arrays are aligned. Each inclusive range in
`winners` specifies the four answers at the **start** of a complete offer.
Only reached values are listed. For the 65 new scalars, `find` re-enumerates
the selected graphs and minimizes them by future choices. The 26,979
reachable scalar values across those 65 yield between 56 and 226 classes
per controller. Origin 1783332700, UID 172740 has 118,489 reachable raw
states, 340 scalar values and 58 distinguishable classes.

## Evidence pins

The archived W32 study and the public baseline share the same roster,
reversal and observer inputs. The following SHA-256 values bind, in order,
the panel bytes, complete gap CSV, initial scalar CSV and canonical catalog
after the new reductions. No original case inventory is used to preselect
the 824. Each hash verification follows the computation it checks.

- Panel `e9e1255be6c5261576b9acd68cac0d7a13e24d4debded7b25a5f30e9d58a6e94`
- Gap ledger `94cd55cb732395ec0183585fbf0594c44dcc8d9f1a912919416ca7ef75ce0b90`
- Scalar baseline `abdafd9039ff86c251027132fbbd833d8024dd29409b9da3989f3878cacd10c7`
- Catalog `ba71ff6d645187c1b55c6a0fa7f5274c0229b5efad3a3085b9a040ca623dee6e`

Review and version new inputs separately. A failed pin needs investigation
before publishing results. The fixed digests describe a historical
reconstruction and cannot serve as validation for a new campaign.
