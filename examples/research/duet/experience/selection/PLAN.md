# Selection on a single reading with unrestricted wiring

The first [ranked study](../memory/ACQUIRED.md) found an evolved response to the change in energy but also imposed an order on the two units. In an exploratory look at the first 30 complete [flexible comparisons](../memory/FLEXIBLE_PLAN.md), 19 raw unrestricted transfers survived ordinary eligibility. Repeating the latest reading eliminated all 19. This choice used partial results of that separate panel. An old pilot origin with this architecture failed after 14,400 ticks but succeeded after 28,800. Both observations are reasons to try the following test on fresh keys. The design is fixed before using them.

## What evolves

Use [selection.cpp](selection.cpp) and [shadow.hpp](shadow.hpp). Every individual starts or is born with a clear internal state. Supply only the raw ending energy of the same surviving individual once per completed tick. Each of two units has its own mutable input, self connection and cross connection. Signed coefficients are expressed from two allele copies, all four internal links are available, and both units can modify all seven action scores. No ordering, offset, intercept, supplied difference, older energy or success flag. Readout takes the sign of the state with motor gain 96. Clip internal state at ±1,023. The two unused second input loci remain silent. The architecture makes cancellation easy but permits feedback and other responses. The initial circuit genes are zero.

Follow the [same W32 rules](../memory/PLAN.md) for reproduction, native behavior, transport, mutation and the staggered site hazard. For each of 96 unused pairs take source 1380000173 + 2357i and host 1390000187 + 2351i for i from 0 to 95. Train two copies at constant risk 224/1,024 for 28,800 ticks with mutation active and eligibility 31. One site environment holds the risk outcome for eight ticks, the other redraws every tick. These environments have the same expected marginal risk, with different realized exposures. Use identical initial native states and ordinary stochastic laws. Neither the carrier counts nor the transfer outcomes influence the sources.

## Four silent controls in every pedigree

Every time an individual is born, record the two actual homolog choices on the two actual parents. Check every active newborn allele against independent reconstruction of the simulator's mutation draws. Transmit four additional pairs of zero-initialized chromosomes using those same parent and homolog choices. Give each silent set its own counter domain from 0x71cf90 through 0x71cf93. Each has the identical 8/1,024 per-locus one-step mutation law with bounds ±3. No silent copy affects the world during training. A regression checks identical native states, circuit genotypes, internal values, parent identifiers and harvest with and without the observer on the two development histories.

Every 2,400 ticks count active and silent carriers of the [two-update algebraic identity](../memory/FLEXIBLE_PLAN.md). Also count those with any unequal aggregate action effect and those where a positive unit change raises gather relative to rest through the identified channels. The latter is a signed structural criterion. Other channels or native scores can still dominate. Report directed cycles separately. The test does not require the motif to be the only mechanism of memory.

For each origin and census define enrichment as (active count − mean of four silent counts) divided by live population, zero after extinction. The silent genomes follow exactly the same successful lineages, including bottlenecks, parent sampling and drift. They do not model an independently evolving world without selection. They measure how much the expressed genes differ from genes mutated on the same pedigree. An elevated fraction could also reflect selection on linked traits within the circuit. Direct readout and replacement tests address function.

## Transfer

At both 14,400 and 28,800 ticks take the usual whole-genome samples into fresh matched hosts. Every host faces risk 384/1,024 with eight-tick hazard blocks. Run 7,200 ticks. At 31 without new mutation compare intact to repeating the latest reading at scoring. At 60 with both mutation systems active compare the same alternatives. At the second checkpoint also substitute silent set zero in the same living donor slots and repeat ordinary intact transfer with all native genes and initial native states held fixed. No shopping among the four sets. Report late breeders from 1,800 through 7,200 and the matched gain-loss replay as in the ranked protocol. Structural fields for the four unexpressed sets are unused and zero in host rows. Missing donors give zero activity. Retain all starts. Retry only identical keys for technical failures.

## Analysis

Run `python selection.py selection.csv --jobs 3 > selection-effects.csv` in this directory. Use `--score-only` on a complete file. Compute a single family of 24 paired contrasts with 20,000 common origin resamples, NumPy seed 138118, two-sided Bonferroni percentile limits at 0.025/24 and its complement. Record all effects, ties and losses.

* At each checkpoint measure enrichment in the exact path and the gather-oriented path for each training environment, and compare eight minus one separately for both measures. Require positive lower bounds for the persistent enrichment and the difference to support excess accumulation specific to persistence.
* At both checkpoints compare survival after persistent versus independent training separately for intact ordinary and intact strict mutating transfers.
* In each intact host condition after persistent training compare later minus earlier survival, later survival above half and later late breeders over the corresponding repeated reading. Require both latter lower bounds above zero for the majority claim in that host.
* After longer persistent training test positive matched gain-loss preference and late breeders over the silent transplant, both in the ordinary intact condition. Require these as well as late breeders over repeated reading for evidence of a useful transferred response.

This comparison cannot establish unlimited growth in complexity. It asks whether a small circuit that receives just one number at a time acquires and uses short memory because the world contains something worth remembering.
