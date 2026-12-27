# Which came first, gathering or reproduction?

**The initial forager stopped gathering too soon. Raising its cutoff restored first-generation reproduction, but almost all populations still died under sustained moderate risk.** A second intervention, reducing the source risk, let all 96 sources complete training even when the original founders had the same 30 energy as every child. In a separate, harsher host, 57 of those transfers survived without new mutation and 43 survived with mutation continuing.

These are the eight matched paths in the [frozen study](PLAN.md) at `a7a187257d591c8829fec8c12234cebfe1d210c7`. All 96 pairs were new. The source conditions came from [four development origins](PILOT.md). Every population used paired centered readings of its own energy, constant exposure within a world, symmetric jungle and local waste transport. Each parent paid 15 and the newborn received 30 in every path. The treatment changed eligibility independently of those transfers.

## What blocked the first generation?

The supplied native gather policy with cutoff 32 stops once energy reaches 32. A gather can add at most three net units before any genetic changes. A child born at 30 therefore cannot exceed 34 without a policy, trait or circuit change. When the original founders started at 30 under eligibility 60 and cutoff 32, no world produced a single birth. With no births there were no inherited mutations.

With native founder reserves of 160–191 or 300, the original adults could pay even without harvesting. At eligibility 60 and cutoff 32 they made 30,026 children together. Only **five** of those children reached 60, and **one** became a parent. All 96 populations died by tick 769. Mutation makes the initial policy ceiling permeable but rarely did so here.

The table follows direct children of two original founders in the first source window. They cannot live beyond that window. Counts pool children across the 96 starts. The opportunity column requires a surviving opposite-sex neighbor, with both agents eligible and resting. Competing mates, available birth sites and population capacity can still prevent a birth.

| Source risk | Eligibility | Cutoff | Founder energy | Direct children | Reached threshold | Eligible rest | Opportunity | First payment |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 224 | 31 | 32 | Native | 35,934 | 30,601 | 30,512 | 26,529 | 15,111 |
| 224 | 60 | 32 | Native | 30,026 | 5 | 5 | 1 | 1 |
| 224 | 60 | 64 | Native | 38,852 | 27,416 | 26,825 | 22,385 | 13,314 |
| 224 | 31 | 64 | Native | 38,854 | 32,537 | 26,941 | 22,523 | 13,408 |
| 224 | 60 | 32 | 30 | 0 | 0 | 0 | 0 | 0 |
| 224 | 60 | 64 | 30 | 11,148 | 8,020 | 7,834 | 6,353 | 5,750 |
| 128 | 60 | 64 | Native | 34,768 | 29,969 | 29,803 | 24,928 | 12,645 |
| 128 | 60 | 64 | 30 | 21,013 | 18,241 | 18,117 | 15,612 | 10,877 |

At the raised cutoff and native reserves, the two eligibility rules yielded similar early payments. Their subsequent trajectories separated. With eligibility 60, 91 populations were still alive after 2,400 ticks but only two after 4,800. With eligibility 31, 95 survived to 14,400. The early policy problem explains why the original animals so rarely reproduced after their first generation. More work is needed to explain the later decline.

## Training and transfer

All counts are out of 96. Transfer requires a living source and a living intact recipient. Each fresh host had **native founder reserves**, eligibility 60 and risk 384 throughout. Every newborn still started at 30. Frozen transfers retain sexual reproduction and recombination. Continuing transfers also retain both native and circuit mutation.

| Path | Source 2,400 | 4,800 | 14,400 | Frozen 1,800 | 7,200 | Continuing 1,800 | 7,200 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| standard | 96 | 96 | 96 | 87 | 84 | 82 | 66 |
| strict | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| adjusted | 91 | 2 | 1 | 1 | 1 | 1 | 1 |
| policy | 96 | 95 | 95 | 84 | 79 | 84 | 65 |
| strict30 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| adjusted30 | 91 | 3 | 3 | 3 | 3 | 3 | 3 |
| mild | 96 | 96 | 96 | 58 | 48 | 55 | 39 |
| mild30 | 96 | 96 | 96 | 68 | 57 | 59 | 43 |

In mild30, all source founders started at 30 and needed 60 to breed. The 13,675 founders who reproduced had gained a mean 35.8 before their first payment. Across the six windows 1,954,252 distinct children both were born and became parents within the same window. Every such first payment followed at least 30 net gain after action and movement expenses. The fresh-host late window recorded 412,694 breeders without new mutation and 223,555 with continuing mutation. No duplicated or selectively suppressed transfer had a late breeder. Nine frozen and 13 continuing origins recorded late breeders before eventual extinction.

## Prespecified effects

Intervals use 20,000 common origin resamples with the planned ten-comparison Bonferroni adjustment. First-payment fractions weight origins equally. The control for frozen late breeders takes the better of duplicating the latest value everywhere and doing so only at units with exactly opposed input coefficients. The continuing control duplicates the latest reading everywhere.

| Effect | Mean | Family interval | Wins / ties / losses |
| --- | ---: | ---: | ---: |
| Original source survival cost, 31 minus 60 | +100 pp | 100 to 100 | 96 / 0 / 0 |
| Direct child first payments, cutoff 64 minus 32 at 60 | +34.46 pp | 33.65 to 35.30 | 96 / 0 / 0 |
| Active source ticks gained at 60 | +2,432 | 2,185 to 2,892 | 96 / 0 / 0 |
| Source survival cost at cutoff 64, 31 minus 60 | +97.92 pp | 92.71 to 100 | 94 / 2 / 0 |
| Adjusted frozen transfer above half | −48.96 pp | −50.00 to −44.79 | 1 / 0 / 95 |
| Frozen transfer improvement, mild30 minus adjusted30 | +56.25 pp | 41.67 to 70.83 | 55 / 40 / 1 |
| Mild30 frozen transfer above half | +9.38 pp | −4.17 to 22.92 | 57 / 0 / 39 |
| Mild30 frozen late breeder advantage | +4,299 | 3,229 to 5,333 | 66 / 30 / 0 |
| Mild30 continuing transfer above half | −5.21 pp | −19.79 to 9.38 | 43 / 0 / 53 |
| Mild30 continuing late breeder advantage | +2,329 | 1,574 to 3,127 | 56 / 40 / 0 |

The first four tests support the policy bottleneck and a remaining cost of stricter eligibility. The requested 224-risk, 60-eligibility condition with the raised cutoff fell clearly below majority transfer. The risk reduction helped. Both information contrasts passed, but both majority transfer claims remained unresolved. The first interval collapses because all 96 paired differences were identical. That does not imply certainty outside this cohort.

## Reproduce

From this directory use Python with NumPy and a C++20 compiler. The first command requires a new output file. Existing results can be rescored with `--score-only`.

```bash
python3 compare.py fresh.csv --jobs 2 > effects.csv
python3 audit.py fresh.csv effects.csv summary.csv
```

The independent reader checked 12,288 stage rows and reconstructed all ten intervals using bootstrap multiplicities. Reanalysis reproduced the original effect file byte for byte. Ten focused tests passed, including agreement on all 16 shared rows with the original moderate study for one old development origin. From the repository root use `python3 -m pytest -q examples/research/duet/experience/founding/test_founding.py`.

Raw data SHA-256 `14d468267be640f0e65292bb86b792d80fd631cb9fc6f5b0c2e6eccef2d4de62`.
