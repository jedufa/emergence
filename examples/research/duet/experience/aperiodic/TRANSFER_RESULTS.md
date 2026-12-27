# Exchanging chromosomes reversed the preference in both populations

At **one selected origin**, exchanging the inherited extra chromosomes
reversed the order of gains and losses that favored gathering. All eight
across-population assignments reversed the sign. All eight corresponding
within-population shuffles preserved it. Survival was more sensitive to
which individual received which circuit.

We chose seed 3810240179 after reviewing the [cross-over](CROSSOVER_RESULTS.md).
The [transfer plan](TRANSFER.md) at d2f93ee preceded these new tests.
Both populations had 512 living agents at 57,600. Every transfer retained
the recipient's native genome and location, energy, age and history.
Rebuild the circuit from the donor's two additional copies and feed it the
recipient's own factual readings. No donor working state was transferred.
No other agent was moved between the populations. Each whole-population
permutation uses every donor exactly once.

## What moved with the chromosomes?

Consider two histories ending at energy 75. In one, energy goes from
77 to 82 to 75. In the other, it goes from 77 to 70 to 75. The signed
preference is the excess fraction gathering only under the first order
over gathering only under the second. Positive means favoring the earlier
gain. Each measurement used this test at the agent's own current balance.

| Recipient | Original copies restored | Shuffled within the same population | Received copies from the other population |
| --- | ---: | ---: | ---: |
| One-step exposure, 500 eligible | −76.2% | −63.8% to −62.0% | +43.2% to +47.4% |
| Two-step exposure, 505 eligible | +53.1% | +42.6% to +46.1% | −52.7% to −50.1% |

These ranges use the four specified permutations at a single observation
time. They are not confidence intervals. The within shuffle measures
the effect of breaking the original pairing between a circuit, native
genotype and local state. The intervention isolated the extra chromosomes
as a causal influence on the sign of this preference for these recipients.
It exchanged whole circuits, including both their internal connections and
their output weights.

## Did survival move as well?

| Recipient history | Extra copies | Survived one-step future | Survived two-step future |
| --- | --- | ---: | ---: |
| One | Restored original | 1/1 | 0/1 |
| One | Shuffled within | 2/4 | 0/4 |
| One | Transferred from two | 0/4 | 4/4 |
| Two | Restored original | 0/1 | 1/1 |
| Two | Shuffled within | 0/4 | 0/4 |
| Two | Transferred from one | 1/4 | 0/4 |

With the two-step chromosomes in the one-step recipients, the two-step
future ended with 452, 509, 512 and 452 agents. The reverse transplant
survived its donor's future once, with 388 agents. A preference flip
did not guarantee survival. Even rearranging the two-step population's
own chromosomes led to four failures on its matching future. A surviving
population can depend on the assignment of evolved controllers to
particular native genotypes and circumstances.

All comparisons derive from one retrospectively selected pair of
populations. Neither the 36 challenges nor the eight across shuffles
are independent evolutionary origins. We cannot estimate how often
transfer succeeds from this test.

## Verification

Reconstructing each original circuit restored its actual working state.
All 64 archived self records matched across both populations, including
the 48 source windows and 16 challenge windows. The runner at 5326d81
simulates both populations from the seed. It verifies the self digests
without reading external tables. Only its new output file is required.

```bash
a=examples/research/duet/experience/aperiodic
python3 "$a/transfer.py" transfer.csv --jobs 1 > transfer-summary.csv
python3 "$a/transfer.py" transfer.csv --check > checked-transfer.csv
```

The measured table has 192 rows. Its SHA-256 is
`8231c2871105206a227605db03537d1a8bd1eb3e45dbe77f0c3c1e9a0efe473c`.
