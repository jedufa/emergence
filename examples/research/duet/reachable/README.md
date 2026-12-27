# Did the exact two-sign rule recur?

The [pilot wiring study](../wiring/README.md) selected three successful treatments from two origins. Here we re-examined **all 96 origins** of curve 3 from the separate [establishment panel](../ESTABLISH.md), including donor extinctions and failed transfers. This is exploratory. We chose the curve and the mechanistic questions after seeing the experiment. No new origins enter the comparison.

## What counts as an exact decision

At full exposure the resource at a site is safe if and only if both A two ticks ago and B three ticks ago were favorable there. We ask whether an individual **gathers exactly in this case** given its own input sequence. We take each fresh host founder before its first decision. We hold its native inputs fixed and vary its energy over 8, 16, 24, 32, 40, 48 and 56. All seven actions compete under the original policy. Any action except gather counts as withholding.

From zero hidden state, repeatedly follow each of the four possible input pairs from every reachable state until no state is added. There are at most 81 states for the four ternary units. From every such prefix state, try all 64 three-pair endings. This exhausts every input history of length at least three, including arbitrarily long prefixes. At decision time the current signs have yet to affect scores. A founder passes at one energy only if every such history gives the correct action at that energy. Passing at all seven requires the **same founder** to pass at every energy.

These are controlled decisions. The test allows sign histories independently of whether that founder could have lived through them or attained the fixed native inputs. Energy enters the native score in integer bins of eight, so the seven probes cover the integer range 8 through 63 at the frozen inputs. Site, age, tick parity and other native inputs stay fixed at the initial host values. An individual moving between sites can carry signs for a different site. Exact use of its own history does not guarantee safe collection in the world.

## Results across all starts

**30 of 96 origins** supplied at least one founder whose action was exact at all seven energies. **41 of 96** did so at one or more energies. All founders were evaluated before any recipient selection. Training had already selected the donors. Of the 96 starts, 51 had living donors and 45 used blank founders. Fifty hosts survived the transfer test. All positive findings below were in these 50.

| Criterion | Founders of 24,576 | Origins with at least one of 96 |
| --- | ---: | ---: |
| Exact action at all seven energies | 541 | 30 |
| Exact action at one or more energies | 1,438 | 41 |
| Exact action at all seven on the four-pair grid from zero | 608 | 33 |
| Passed that grid but failed on a longer history | 67 | 18 |
| Hidden state always distinguishes safety | 7,984 | 44 |
| One unit alone always distinguishes safety | 7,710 | 43 |
| Three units match the pilot functions | 6,672 | 37 |
| Matches those functions and acts exactly at all seven | 427 | 25 |
| Separately recoverable A2 and B3 in every history | 0 | 0 |

The counts overlap. A passing four-pair grid tests just one earlier pair before the three relevant updates. All 67 apparent extra successes failed on some history of length five or more. At energies 8 through 56 respectively, the counts of exact founders were 695, 772, 861, 935, 1,036, 1,137 and 1,264.

Of the 13,056 inherited founders across the 51 hosts with living donors, the median number exact at all seven energies per host was **2 of 256**, with a range of 0 to 79. The 541 exact founders came from 491 distinct donors counted within origin. Sampling with replacement and shared ancestry make the founders dependent. Six hosts survived with no exact hidden code among their sampled founders. Twenty survived with no exact action at all seven energies. Founder perfection at these probes was not necessary for population survival. The census gives no estimate of the causal contribution of the exact founders or the performance of their descendants.

## What was stored

We classified final hidden states by the four possible A2 and B3 combinations. Exact safety coding means that no state reached by a favorable pair is reached by an unsafe pair. This allows any decoder. Recovering both signs separately would require all four sets to be disjoint. No founder achieved that. Even when a code exists, the native action scores need not express it.

To check the pilot explanation we searched the four units for three signed functions, allowing any order and internal polarity. Favorable signs are coded +1, adverse signs −1. The first unit holds B1. The next holds the sign of A1 + B2. The last holds the sign of A2 + B3. Every function has to match on every history of length at least three. These are functional matches. There was no selection of links by lesion or claim that a particular connection was necessary.

### A different solution using two units together

Eight of the 541 founders exact at all seven energies needed multiple units for decoding. They were sampled from eight different donors in the **same origin**, index 29. Here is one example chosen after the census. Host UID 22 inherited donor 197306. In raw inputs favorable is A = −1 and B = +1. With units x, y, z, w in index order the simultaneous update is

- Next x = sign(A − 4z − 2w).
- Next y = sign(−4B + 2y).
- Next z = sign(2A + 2y).
- Next w = sign(5z − 2w).

The y unit always stores −B, so the z value just before the most recent update equals sign(A2 − B3). When this value is −1, both inputs were favorable and the new (x, w) is (+1, −1). When it is +1, both were adverse and the pair is (−1, +1). For mixed signs z was zero and both new units take the sign opposite to the previous w. That previous w cannot be zero here. The first z is ±1, making w nonzero on the second update, and w stays nonzero thereafter.

Thus **(x − w) / 2** codes the delayed joint vote. Neither x nor w alone suffices. The circuit adds 96 × (6x − z − 5w) to the gather versus rest margin. We checked the native action among all seven choices across 29 reachable prefix states, 64 endings per state and all seven energies. This individual gathered exactly on the favorable pair and rested otherwise.

## How the replay was checked

The source seeds were 930000023 + 2053i and the fresh host seeds 940000027 + 2069i for i from 0 to 95. The four sign conventions rotate over successive origins. We replayed four common stages and the three remaining curve-3 donor stages, up to 34,800 source ticks. Each fresh host then ran the original 1,800-tick intact transfer test with mutation disabled and sexual transmission intact. The census occurs before that transfer test. We did not replay the alternative curves or intervention arms.

Each fresh host starts with 256 founders. Where the source was alive they sampled entire genomes with replacement from surviving donors. The replay checks every circuit, policy and trait allele against the specified draw, positions and initial energy against ordinary host initialization, and zero starting hidden state. An extinct source leaves the host with its ordinary founders and blank circuits. We independently reconstruct all 81 × 4 transitions for every founder from the two circuit chromosomes. The actions come directly from the native controller with the evolved score additions.

All **768 rows** matched on every archived counter. The original CSV has SHA-256 `9dfa14382bc625cc3fdc45d05ef1fe9852a2a8e604c5d3456c44402650e7d729`. This checks replay consistency. The archive itself does not contain founder genomes or state hashes.

## Reproduce

From this directory use g++ with C++20 on a little-endian host, Python with NumPy, and pytest for tests. The replay needs the original complete `establish.csv` and creates a fresh directory. It uses two workers by default. The analysis creates new CSVs and refuses to overwrite an existing census.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 recover.py /tmp/duet/establish.csv /tmp/duet/reachable
python3 analyze.py /tmp/duet/establish.csv /tmp/duet/reachable
python3 -m pytest -q -o addopts= test_reachable.py
```

`replay.csv` contains the eight checked records per origin. Each headerless file from `000.csv` through `095.csv` gives one founder per line. The first two fields are host and donor IDs. A zero donor marks the blank fallback. Next come two 52-coefficient chromosomes, each in A input, B input, recurrent matrix by receiving unit and output matrix by action order. The following field gives 81 × 4 two-digit successor codes. States use base three with unit zero the least significant digit and trits 0, 1, 2 encoding −1, 0, +1. Inputs are in favorable/favorable, favorable/adverse, adverse/favorable, adverse/adverse order. The final seven fields give native action digits in state order, one field per energy from low to high.

`founders.csv` gives individual results. The signed unit indices in `path` start at zero and show the first functional match up to sign. `origins.csv` totals the founder counts by origin, alongside donor and intact host survival and the number of distinct donors drawn.
