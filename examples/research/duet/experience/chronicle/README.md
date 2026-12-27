# Replay one world from the first generation

From the repository root, run this on a little-endian Linux CPU with Python 3.10+ and g++ with C++20. No GPU, Python packages, saved population or external data file is required.

```bash
python3 examples/research/duet/experience/chronicle/replay.py
```

The default is the first surviving example in archive order. To watch the first failure instead, append `--origin 0`. Use any index from 0 to 95. Add `--trace my-run` to create a new folder with CSV tables and the full binary log. Add `--verify` to repeat the run in a separate process with another build. The second build uses GCC's automatic variable pattern initialization. We tested both with g++ 14.2.0.

Each process starts from the seed. It generates every event in one world. At 57,600 completed ticks the risk threshold changes. The same population continues for up to 14,400 further ticks. There is no donor, recipient, checkpoint import, replacement founder or intervention in the simulation. The archive fingerprints and the read-only action probes cannot feed information to agents. An exact replay adds no new evidence about the survival rate.

## What starts blank

Only the added circuit starts blank. The model uses the [serial CPU adapter](../../../../../engine/perf/cuda_full_evolution_v2/native/serial_host_v1.hpp) for the W32 kernel together with a [research setup](../../../w32_study.hpp), [energy and risk rules](../memory/cell.hpp) and [inherited circuits](../../model.hpp). These results describe that combination. They cannot establish that the original project or its unmodified GPU configuration evolved memory.

- The 32 × 32 torus starts with 256 randomly placed founders and has 512 agent slots. Their native policy already encourages gathering below energy 64 and resting at or above 64. Lower action indices win ties. This native policy also sees ordinary local features, coarse energy, age and clock parity. It can mutate. The initial sex trait comes from W32. All other trait alleles start at zero. Founder slot zero has native health 2, the others 100.
- Every founder and newborn starts with 30 energy. Both parents must have at least 60 and choose rest. Rest costs zero net energy before any birth. Each committed parent pays 15 after the family adjustment. Every first payment thus requires a net gain of 30. The world still grows food, and the added memory has no upkeep fee.
- A site has a fixed random phase and successive eight-tick hazard blocks. A nonempty gather pays the one-unit debit, then gains or loses the local uptake, generally four to seven units when enough stock remains. Spoilage thresholds are 144/1,024 during ticks 0–57,599 and 384/1,024 from tick 57,600. They apply even to a block crossing the switch. Symmetric jungle and divisor-four waste exchange run with native clearance.
- At each birth the native genome recombines in blocks of eight loci, with mutation probability 2,048/65,536 per allele. The added circuit inherits one whole 22-locus copy from each parent. Its mutation draws have probability 8/1,024 per allele, using unit steps bounded at ±3. Newborn hidden state is zero. Circuits do not receive a reading until the end of their first completed action.
- Two signed input weights read the same raw ending balance. Heritable ranks allow one directed connection from the lower to the higher rank. A tie allows none. Each internal sum clips at ±1,023. The sign of each unit contributes to all seven action scores through inherited motor weights at gain 96. This provides a powerful prior for subtraction. The successful ordering, signs and action preferences must evolve.

## Two histories

These were the first failure and first success in the existing archive. Each time below is the zero-based tick of an event. Population counts use completed ticks.

| Observation | Origin 0 · 1855422096 | Origin 1 · 1832378205 |
| --- | ---: | ---: |
| First birth | 12 | 12 |
| First child with a circuit mutation | 12 | 12 |
| First comparison birth | 1,991 | 2,942 |
| First comparison carrier to reproduce | 3,578 | 3,144 |
| First comparison favoring gather over rest after a gain | 5,943 | 3,774 |
| First eligible gather decision changed by repeating the latest balance | 5,982 | 3,789 |
| Carriers / living after 57,600 ticks | 225 / 512 | 291 / 512 |
| Births in the preceding 2,400 ticks | 8,004 | 7,594 |
| Births during high risk | 547 | 41,644 |
| Carriers / living after 72,000 scheduled ticks | 0 / 0 | 437 / 441 |

**Origin 1.** Agent 8372 was the first comparison carrier and later helped produce child 8853. Its comparison added zero to the gather versus rest margin. At tick 3,789 a different agent, 10499, had just gained four units on a harvest, taking its balance from 69 to 72 after the one-unit debit. It gathered again and gained another four before costs. On the same native inputs, repeating 72 would have produced rest. At tick 57,602 a similar decision by agent 172481 after a gain of five led to a spoiled harvest of −5. The episode survived despite that local setback.

**Origin 0.** The first comparison appeared earlier here. At tick 5,982 agent 14974 rested after a spoiled harvest took it from 77 to 72. Repeating 72 would have triggered gathering. Even an apparently useful response and a full population at the switch did not guarantee persistence. This world became extinct 1,120 ticks into high risk.

Every one of the 96 worlds had a comparison birth and an eligible gather decision changed by the probe before the risk increase. The presence of this response by the switch therefore cannot separate successes from failures in this set. These are first observations across different agents, without an inference of continuous descent from any one of them.

## Reading the trace

A comparison carrier has a structural channel with current coefficient `direct` and previous coefficient `link × delayed = −direct`. Before clipping it represents the change in ending balance up to sign. A positive `margin` means that channel would add `96 × margin` to gathering relative to resting after a gain. Other scores can outweigh it. A structural count alone says little about behavior.

`firsts.csv` records births, parenthood and individual choices. Ticks are zero-based. The first action probe in each period shows the first eligible change **between gather and another action** when the older balance is replaced with the latest balance for one decision. It requires two readings in that period, a prior nonempty harvest with magnitude above one and both energies in 1 to 1,023. Only the factual action enters the world. The alternative is a diagnostic score, with no descendants or predicted payoff. Action numbers 0 through 6 are rest, north, east, south, west, gather and attack.

`windows.csv` contains the exact original rows. Its `background` field always gives the source risk, even in the four high-risk `hard` windows. A breeder is born and becomes a parent within the same measurement window. At the boundary, only counters and cohort flags restart. The probes in `firsts.csv` are separate from the historical windows' probe fields. After extinction the world clock stops and the remaining windows contain zero activity.

## What the checks prove

At the [locked revision](PLAN.md) `931425fda6a11c215a2c13c03026256a99d394f4`, all 2,688 archived rows matched byte for byte. Across 6,604,761 ticks, the event stream accounted for 20,183,933 births and 20,174,084 deaths. All 96 runs started from their own seeds, and 72 were still alive after 72,000 ticks. For indices 0 through 7 we rebuilt with a different optimization setting and automatic variable initialization. The 232 boundary records and full event streams matched exactly across builds. The [new reference hashes](proofs.csv) permit later replays of each origin to check those same outputs.

The original archive has aggregate rows. The new [audit](PLAN.md) adds state and event digests. Both builds use the same serial model, so a bug shared by the two builds can survive this check. See the [original experiment](../memory/UNBROKEN.md) for high-risk, low-risk and timing interventions. This single trajectory cannot identify a causal survival effect, establish selection for anticipating spoilage or prove that a particular first mutant founded the surviving population.

The optional `episode.bin` contains little-endian, fixed-width data. First come the 1,024 unsigned 32-bit site phases and the founding snapshot. Each window then stores all native lifecycle events in order, followed by its snapshot. Event counts are births plus deaths in `ledger.csv`. The struct format is `<5Q4H` for tick, event ID, agent ID, both parents, kind, site, status and reserved. The event ID packs the kind above the low 48-bit slot. Every snapshot contains the entire 265,472-byte initialized native row, then 512 circuit records in slot order including inactive slots. Each circuit record has 44 signed allele bytes, two signed 32-bit hidden integers and two one-byte cohort flags. No container, pointer, struct padding or scratch buffer enters the hashes.

`ledger.csv` reports SHA-256 per boundary for the site phases followed by the native row, all circuit records, and all events since the previous boundary. `checks.csv` reports hashes of the complete binary tape and the headerless LF-terminated CSV records for each origin. The ledger and firsts digests omit the two added origin and seed columns. The optional full-panel commands are in the [plan](PLAN.md).
