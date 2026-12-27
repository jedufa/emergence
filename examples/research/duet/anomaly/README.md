# Why one recipient survived a mistimed forecast

Only one of the 96 transport sources in the [recovery study](../recovery.py) established a population through 7,200 ticks under any of the four mistimed forecasts. We selected it **because it was the exception**. The mechanism below concerns that one source. The additional worlds are independent recipient draws from it, each with a new landscape, site-time sequence and sample of donors. They cannot tell us how often the mechanism evolves.

**Changing the timing exposed another useful response.** With the usual two-tick A forecast, 32 of 32 new recipients survived. With only one tick of A lead, 4 of 32 survived. Replacing either sign with unrelated information eliminated that rescue. Two rare inherited circuit chromosomes rose to high frequency, with different consequences when tested separately.

## What changed at one tick

The ordinary task needs a favorable A from two updates ago and a favorable B from one update ago. A1 delivers the same A information one tick later. The hazard schedule at each site stays unchanged. Both useful signals then arrive together, one update before the decision. Removing recurrent input still lets the previous update affect the current scores.

We replayed transport source 980168897 and original recipient 990174339. Both favorable signs are +1. All 21 checked records agreed on every archived count, covering the five donor stages and two windows each for the intact arm, both noise controls, recurrent cut and four timing shifts. Each new recipient started with the same 256 founders across arms within its seed. We turned off new mutations in both genomes. Sexual reproduction, segregation and selection continued throughout.

| Forecast or intervention | Original late breeding children | Surviving new recipients out of 32 | Mean late breeding children across all 32 |
| --- | ---: | ---: | ---: |
| A2, B1 | 23,693 | 32 | 23,674.2 |
| A1, B1 | 24,957 | 4 | 3,009.6 |
| A3, B1 | 0 | 0 | 0 |
| A1, B2 | 0 | 0 | 0 |
| A1, B1 with unrelated A | 0 | 0 | 0 |
| A1, B1 with unrelated B | 0 | 0 | 0 |
| A1, B1 with recurrence cut | 23,337 | 32 | 23,267.1 |

Late counts include children born during ticks 1,801–7,200 that themselves bred by the end. In the original host the recurrent cut at ordinary timing yielded zero late breeding children. Its rescue at A1 is consistent with the shorter task no longer needing a recurrent delay.

## What changed genetically

Each number below identifies a complete chromosome of 36 circuit coefficients, assigned in order of first encounter in the donor census. Copies 50 and 161 each occurred only 4 times among the 1,024 chromosomes of 512 living donors. Neither was present as a homozygote. The original host started with three copies of 50 and one of 161, each in a heterozygote.

| Original host, A1 | Alive | Copies of 50 | Homozygotes for 50 |
| --- | ---: | ---: | ---: |
| Start | 256 | 3 | 0 |
| Tick 256 | 287 | 24 | 1 |
| Tick 512 | 75 | 33 | 5 |
| Tick 1,024 | 512 | 458 | 141 |
| Tick 1,800 | 512 | 677 | 262 |
| Tick 7,200 | 512 | 996 | 487 |

With ordinary A2 timing, both chromosomes disappeared by the tick 384 census in this same host. Across the four surviving new A1 recipients, two finished with 1,024 and 874 copies of 50. The other two finished with 1,021 and 854 copies of 161.

The archived response was sensitive to the initial three copies of 50. Replacing them with 196, the unique closest donor chromosome by total absolute coefficient difference, led to extinction. Changing just the weight from unit 1 to 0 in those copies from 0 to +1 also led to extinction. Replacing 161 with 59, a donor chromosome differing only at the unit 1 output to gather, preserved survival.

**Neither chromosome is generally necessary.** For the same 32 new seeds, replacing 50 with 196 gave 6 survivors, the single-link change gave 6, replacing 161 with 59 gave 4, and replacing both gave 6. Only one of the latter six was among the four original successes. These substitutions can introduce other routes to survival and change the subsequent course of selection. The edited arms were chosen after inspecting the enriched chromosomes.

## Two ways to survive

We reused the first eight new hosts and changed only their circuit chromosomes. Each all-founder arm sets both copies in all 256 agents. This holds the circuit constant in descendants while the native genome can still segregate.

| Circuit supplied to every founder | A1 survivors of 8 | A2 survivors of 8 |
| --- | ---: | ---: |
| 50 | 8 | 0 |
| 161 | 8 | 8 |
| 196 | 4 | untested |
| 50 with the one link changed | 5 | untested |
| 59 | 0 | untested |

With all founders carrying 50, replacing either input separately at A1 gave 0 of 8. With 161, replacing either input separately at either timing gave 0 of 8. For 161, disabling recurrence gave 8 of 8 at A1 and 0 of 8 at A2. A smaller substitution illustrates sensitivity to initial numbers. After replacing every existing copy of 50 with 196, giving only founder ID 1 two copies of 50 gave 1 of 8 A1 successes. Giving two copies to each of IDs 1–8 gave 7 of 8. Giving those eight founders two copies of 196 instead gave 4 of 8. These are exploratory manipulations of specific founder positions.

For a 50 homozygote, unit x stores −B and unit y stores −A. With the third unit z, the circuit adds 192 × (−3x − y + z) to the gather versus rest margin. Both latest signs affect this margin directly. This circuit supported the shorter timing reliably in the eight hosts.

For a 161 homozygote the simultaneous update is

- Next x = sign(A − 2B + y).
- Next y = sign(−3A + x).
- Next z = sign(2A + B + 2x − 3y + z).

The circuit adds 192 × (−2x − 2y + z) to the same margin. The parenthesized expression reaches **5 precisely when A2, A1 and B1 are all favorable**. Otherwise it is at most 3. The test checks every earlier hidden state and all input pairs. Gathering preferentially on that triple is useful for either A timing. The peak is an exact property of the score contribution. The native policy can still choose to gather below the peak or take another action.

To test actual choices we used each individual's native policy at one common host slot, with the original host's initial inputs there, varying energy from 8 to 56 by eights. We tried all 64 three-pair histories from empty state. A two-sign test requires gathering exactly for the all-favorable pair while varying both signs in four combinations, with the remaining history and energy held fixed. The triple test requires the analogous response across all eight combinations. Each individual contributes 112 two-sign or 56 triple comparisons.

- In the original host the A1/B1 passing fraction went from 9.29% before selection to 67.34% at tick 7,200 under A1. No founder initially passed a majority. At the end 505 of 512 did. The A2/B1 fraction fell from 71.61% to 31.91%.
- With 161 supplied to all founders in the eight hosts, 67.25% of triple comparisons passed before selection. They gathered on 99.98% of all-good trials, 32.73% when only A2 was adverse, and 4.07% when only A1 or only B1 was adverse.
- The controlled probe describes potential action at a fixed native state. An animal's position, resources and recent history covary in the simulation. These figures do not estimate the fraction of correct decisions in the field.

The exception combines sensitivity to timing with rapid selection on inherited variation. We did not observe a single individual learning a new timing. A failure of one retiming control to kill a population can coexist with strong dependence on both signals.

## Reproduce

From this directory use Python with NumPy, g++ with C++20 and the original `recovery.csv`. The output directory must be new. Execution uses a single CPU worker. Recipient seeds are 995000053 + 1987i for i from 0 to 31, plus the archived recipient for replay. Tests use pytest.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 audit.py /tmp/duet/recovery.csv /tmp/duet/anomaly
python3 -m pytest -q -o addopts= test_audit.py
```

The headerless `worlds.csv` and `edited.csv` use the recovery header. The `_start` rows cover the initial 1,800 ticks. `copies.csv` lists the donor chromosomes. `agents.csv` contains both chromosome IDs and action codes in energy order, then ternary state order with unit 0 least significant. `dual/` holds the corresponding 161 controls and standardized founder probes. `census.csv` summarizes the probes, with three-letter columns in A2, A1, B1 order. The `first_` and `second_` control labels refer to one and two ticks of A lead respectively.
