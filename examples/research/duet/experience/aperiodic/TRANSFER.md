# Can an inherited preference change sides inside the living world?

This is a **retrospective case**. We chose seed 3810240179, index 24 in
the [cross-over](CROSSOVER.md), after identifying it as the only origin
where both histories reached 72,000 under the matching future and both
went extinct under the other future. This cannot estimate prevalence.
These rules fix a small perturbation study before running transfers.

## Intervention at tick 57,600

Replay both masked populations from their common founding seed through
the end of mild exposure. Require all 512 slots occupied on both sides.
Leave native genomes, native expressed policy, ID, age, health, energy,
site, environmental state and actual balance history unchanged. Replace
the two additional chromosome copies together from a donor agent. Silent
size counters stay with the recipient. Re-express the circuit under the
original rule and rebuild working state from the recipient's own last
six balances or all available if younger. Complete every transfer before
the first new decision.

* **Self** installs each agent's own current copies. Require identical
  working states after reconstruction and all measurements matching the
  previous intact cross-over.
* **Within** uses a permutation of all donors in the same population.
  This breaks the local pairing between the native and added genotypes.
* **Across** uses donors from the other exposure, with the same mapping
  of source slots to recipients as in the paired within test.

Use four deterministic Fisher–Yates permutations with stream 0x71d2a2,
key {3810240179, 1} and permutation indices 0 through 3. Preserve whole
chromosome pairs. Use the same slot permutations in either direction.
The selected agents can be close relatives. Slots do not establish
corresponding biological identities across the two populations.

## Outcomes and controls

Measure the opposite-order preference from the [cross-over](CROSSOVER.md)
at that single boundary in each recipient population after each transfer.
Report whether its sign follows the donor exposure, the paired differences
and ranges over permutations. For each transformed population copy the
entire state into two challenges on the same independent one- and two-step
site fields used before. Keep mutation and birth active. Compare counts
reaching 72,000 and duration capped at 14,400 ticks. Check each self
restoration against all 32 earlier measurements, including all 24 source
windows and both sets of four challenge windows.

Describe a transfer of preference only if the expected sign holds after
each within shuffle and reverses under every paired across shuffle in
both recipients. Report the fate of those same populations in each
future separately. A swapped genotype can be incompatible with the
resident genome and physiology. An apparent failure to transplant
survival cannot by itself establish lack of causal influence. All tests
concern one origin and four permutations. No inferential p value.
