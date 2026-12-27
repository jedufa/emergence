# The first comparison appeared early and its circuit copies disappeared

**A motor-linked energy comparison appeared in 95 of 96 evolving donor populations. Only 52 populations established in the ordinary fresh host.** In those 52, the median first appearance was at tick 2,090. The median earliest comparison on a circuit chromosome strand that actually reached a surviving comparison carrier was at tick 5,919. No surviving endpoint retained a circuit chromosome strand from its population’s first motor carrier.

This is an [exploratory pedigree reconstruction](PLAN.md) of the [two-unit acquisition experiment](../memory/ACQUIRED.md). We knew the outcomes before designing it. No new origins were sampled. All 864 archived rows for the initial census, six donor windows and two intact host windows matched exactly. This includes births, breeding children, mutations, live probes and the genotype counts.

## How comparisons formed

The ordered circuit admits a single directed link. Write E for the latest energy. A sender can store +E or −E. A receiver can combine its own signed E with the previous sender value. We count a **delta** when the resulting coefficients of current and previous E are nonzero and opposite, before clipping. We count a **motor** comparison when that same unit has different coefficients for at least two actions. The comparison can then change score differences. It might still be irrelevant to the winning action.

Across 4,249,108 donor births, we reconstructed the exact circuit chromosome drawn from each parent and tested the selected pair before and after new circuit mutations. Mutation was necessary for a particular birth only when that pair did not already have the property.

| First property | Origins | Median tick among appearances | Required mutation | Both copies intact | Pair already sufficient, other changes |
|---|---:|---:|---:|---:|---:|
| Delta | 95 | 1,770 | 55 | 30 | 10 |
| Motor | 95 | 2,029 | 52 | 35 | 8 |

The first delta and motor comparisons occurred in the same child in 71 origins. Neither parent expressed the relevant property at any first occurrence. Of 848,978 motor-comparison births over the complete donor period, 26,117 had two parents lacking that property. For those births, 4,601 required a new mutation, 15,699 arose from two unchanged circuit copies and another 5,817 already had a sufficient pair. These pooled counts weight prolific populations heavily. Even with new mutations disabled, recipient reproduction produced another 2,450 motor comparisons from two parents lacking one. Earlier mutations supplied the standing variation in these pairings.

## Which carriers contributed to the endpoint?

We tracked each of the two physical circuit chromosomes through the actual parental copy draws. **Any** allows subsequent mutations or gaps in expression. **Continuous** requires expression in each intervening individual on that strand. **Unchanged** also requires no change to any of the 22 alleles on that chromosome. The other chromosome can change in all three analyses. A strand can be a passenger.

The timing columns give the median earliest qualifying birth tick within each set of origins with an endpoint motor carrier. The same origins contribute to all four columns in a row.

| Endpoint | Origins with motor carriers | Living motor carriers | First in population | Any | Continuous | Unchanged |
|---|---:|---:|---:|---:|---:|---:|
| Donor at 14,400 | 80 | 22,598 | 2,055 | 7,321.5 | 10,323 | 11,467.5 |
| Sampled founders | 79 | 11,316 | 2,081 | 7,387 | 10,327 | 11,448 |
| Host at +7,200 | 52 | 26,602 | 2,090 | 5,919 | 8,686 | 11,793 |

Each successful host included at least one motor carrier with a continuous unchanged strand reaching back into the donor period. The median within-origin delay from first motor appearance to the earliest carrier on any eventual host strand was 3,676.5 ticks. This is a retrospective measure. It cannot tell an observer at that tick which lineage will succeed.

### Family descent and physical inheritance

We checked the surprising zero by independently replaying the same 96 origins. A [reverse traversal](backward.cpp) retained a birth graph, propagated the endpoint sets to both parents and separately walked each physical chromosome back through the actual copy choices. It agreed with every forward root, including missing events. A [synthetic test](backward_check.cpp) also exercises cases where a first carrier’s strand persists, disappears, or passes through an individual lacking the property.

| First carrier | Reproduced | Children | Family reached final donor | Family reached final host | Physical strand reached either |
|---|---:|---:|---:|---:|---:|
| Delta | 53 of 95 | 156 | 15 origins | 12 origins | 0 origins |
| Motor | 52 of 95 | 189 | 16 origins | 12 origins | 0 origins |

In all 16 donor populations with surviving family descendants of the first motor carrier, **every living individual** descended from it through one or both parents. This also held for all 6,144 individuals in the 12 related final hosts. Yet neither of the first motor carrier’s two circuit copies had a physical transmission chain to any final individual, even allowing subsequent mutations and including individuals lacking a comparison. The first carrier’s other genetic contributions and ecological effects remain unknown. Identical allele values could also persist via other ancestors.

The per-origin records in `backward.csv` give direct children of the first carrier, living relatives, physical strands reaching living individuals and the corresponding carrier subsets. Each endpoint individual counts once even when both branches reach the same ancestor.

## Did the first comparison favor gathering?

As a supplementary check, we isolated the comparison unit's contribution to **gather versus rest**. For receiver r, its gather-minus-rest score changes by 192 × sign(input weight r) × (gather weight r − rest weight r) between a fall and a rise of the same size, absent clipping of the stored level. The native policy, other unit and five competing actions still matter.

| Motor event | Origins | Favors gather after rise | Tied | Favors gather after fall |
|---|---:|---:|---:|---:|
| First, every donor with a motor appearance | 95 | 19 | 61 | 15 |
| First, successful host subset | 52 | 12 | 31 | 9 |
| Earliest on any surviving strand | 52 | 40 | 7 | 5 |
| Earliest on a continuous strand | 52 | 48 | 4 | 0 |
| Earliest on a continuous unchanged strand | 52 | 51 | 1 | 0 |

An early algebraic comparison was common, including in 15 of 16 donors that died. Its existence reveals little about action priorities, abundance or persistence. Comparing the same successful origins at different retrospective milestones shows that later retained variants often contributed in the useful direction. This selection of endpoints cannot establish that the isolated coefficient caused establishment.

## Three first motor comparisons

These are the lowest-index donors for each observed route. Unit indices start at zero. The full parental, selected and offspring chromosomes and their expressed sums are in `examples.csv`.

- **1280006352, tick 835, child 3256.** The selected pair lacked an input to unit 1 and had tied ranks. Two changes in one inherited copy added that input and raised unit 0's rank. The positive link from 1 to 0 now combined the previous energy with the negative current energy. The resulting comparison affected the attack score. This donor eventually died.
- **1280002126, tick 2,232, child 8039.** One parent had tied ranks and the other permitted the wrong link direction for its alleles. The two unchanged selected copies gave ranks (1, 0), signed inputs (+1, −1) and a positive link from 1 to 0. Unit 0 now represented current minus previous energy. Its unequal output penalized one movement direction after a gain. This donor survived but its host died.
- **1280000013, tick 1,851, child 6529.** The selected pair already gave unit 1 the current energy minus the previous value from unit 0. A new mutation increased unit 0's attack coefficient, leaving the comparison intact. The host survived. The earliest comparison on a surviving host strand in this origin occurred at donor tick 3,411.

## Reproduction

The tracing protocol and forward replay used archive `3ff920fe4bb587382c5fd78f67e76b953b76a530`. The independent reverse check used the same archived simulator with the additional audit files. Use this directory, the original `acquire.csv` and an empty output directory.

```sh
out=$(mktemp -d)
python -m pytest -q test_origin.py test_backward.py
python trace.py acquire.csv "$out/ancestry.csv" --jobs 2
python backward.py acquire.csv "$out/ancestry.csv" "$out/backward.csv" --jobs 2
python describe.py acquire.csv "$out/ancestry.csv" > "$out/summary.csv"
python describe.py acquire.csv "$out/ancestry.csv" --examples > "$out/examples.csv"
```

With existing records append `--score-only` to the two replay commands. This validates stored fields without recreating the worlds. The [plan](PLAN.md) describes the route labels, chromosome encoding, timing and missing-event codes. In `summary.csv`, columns starting with `carrier_` restrict the summary to origins with a live endpoint carrier. The direction tally and the distinction between ordinary family descendants and chromosome paths are supplementary checks added after the initial replay.
