# Selection on a supplied two-tick response

This is a diagnostic follow-up to the [timing study](../RESULTS.md). Read the [design](PLAN.md) and [findings](RESULTS.md). All populations are new W32 founders. There is no training phase. The added circuit starts blank in residents. We introduce a single fixed chromosome in each trial and let the normal mating, reproduction and resource rules determine how many copies remain.

## Reproduce

Run from this directory on a little-endian Linux CPU with a C++20 g++, Python and NumPy. Use a fresh path for each output. The runner compiles against the checked-out serial engine, uses at most two workers, and writes 80 ordered blocks of 210 rows. No device tools or network access are needed.

```bash
mkdir -p /tmp/w32-invasion
python3 run.py /tmp/w32-invasion/panel.csv
python3 score.py /tmp/w32-invasion/panel.csv /tmp/w32-invasion/tables
python3 -m pytest -q -o addopts= test_invasion.py
```

The two evolved chromosomes are included as constants. For an independent check against the earlier census, run `python3 donors.py /tmp/w32-timing/wiring.csv` with the [wiring export](../README.md). Rank by abundance at tick 5,400 among strictly correct homozygotes in the 64 positive-good source origins. Count identical network chromosomes across those populations, breaking ties lexicographically. These are examples of successful genomes under this criterion. They are not selected by performance in this experiment.

## Reading the data

Each origin uses nested placements in the same randomly ordered set of 256 founders. The dose counts network chromosome copies among 512 at placement. One copy is heterozygous. All other doses start as homozygous founders. The rest of the population has blank circuits. A parent passes one whole network copy, chosen at random. All new mutation is off. W32 still segregates its two native genomes and recombines native blocks. A newborn starts with zero hidden state.

| Arm | Supplied marked chromosome |
| --- | --- |
| tag | Input to unit 0 only, with no effect on action scores |
| minimal | Sign to unit 0, unit 0 to unit 1, unit 1 to gather, all three weights +1 |
| cut | Same as minimal, skipping recurrent terms during state updates |
| noise | Same as minimal, with unrelated independent signs |
| recent | Sign to unit 0, unit 0 to gather, both weights +1 |
| first, second | Two intact donor chromosomes from the prior census |

All risks are per 1,024 *given an unfavorable sign*. Strength 256 uses extra clearance every tick. Strength 1024 uses ordinary clearance. Each sign is favorable with probability one half. Only harvesting yields a payoff. A response can change any action via the ordinary score comparison.

- `panel.csv` records observations after tick counts 128, 512 and 1,800, with elapsed time stopping at extinction. Counts of living copies, carriers and originally marked founders are instantaneous. Births, breeding children, intake and parental credits are cumulative. A breeding child was born in the trial and became a parent at least once by the observation. Each originally marked individual earns one direct credit per child. A child of two marked founders contributes twice. The count excludes credit to later descendants. Ordinary lifespan limits guarantee that the two later observations contain no original founders.
- `arms.csv` averages over all starts. The share is marked chromosomes divided by twice the live population, zero after extinction. Retention means any marked copy and fixation means every live chromosome is marked. Parent credits are per initially marked founder. Spoiled is the pooled fraction of nonempty gathers yielding a loss. Net intake is the cumulative signed food amount before upkeep. Two columns split the difference from the tag into contributions from pairs where both worlds survive and pairs where only one survives. Both terms use all 80 starts as denominator.
- `contrasts.csv` contains origin-level paired differences, raw and adjusted bootstrap bounds, and counts of positive, zero and negative differences. The positive flag is a numerical interval check. A zero-width interval in a sample of ties does not resolve uncertainty about rare outcomes.

## Why the first donor can match the minimal response

With ordinary mutation disabled, founders and their descendants share the same native foraging weights. Rest scores zero and gather scores 128 − 32 × floor(energy / 8) at positive energy. Each of the other five actions starts at −1,024. The original controller keeps rest in a tie with gather. These facts can be checked in [the founder initializer](../../w32_study.hpp) and [the serial decision code](../../../../engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu).

Let k be the number of marked chromosomes in an agent, either one or two for a carrier. The minimal controller adds 96k times the sign encountered two decisions ago to the gather score. It adds zero until the agent has processed two inputs. The sign is the one the agent saw at its earlier location. The environment prices the harvest using the earlier sign at its current location.

The first donor stores the negative input in unit 0. With old unit values u and v, unit 1 becomes sign(−3u − v). Once u is nonzero it dominates v, recovering the favorable polarity after the second update. Initial states are zero. The gather increment is exactly the same as for minimal. The largest extra movement or attack contribution has magnitude at most 576. Rest remains zero. As a result every action and its consequences should be identical to minimal in this particular background. The equivalence need not survive a change in ordinary policy.

The second donor stores the negative input in unit 1. Its unit 0 becomes sign(−u + 2v), the negative two-tick sign at decision time once both inputs have arrived. After those inputs the extra gather-minus-rest score is 96k times **three times the older sign minus the more recent sign**. This donor can discriminate the old sign but changes the strength of the response with the newer one. A perfect ordering of two signs does not determine the balance between gathering and resting to mate.
