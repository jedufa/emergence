# Can useful history evolve without the even / odd tick feature?

Use the [empty initial chromosome](../empty/PLAN.md) under a new site hazard.
The 256 scattered founders start at energy 30 with the prepared gathering
policy and zero added loci. Keep the six-unit ceiling, blank additions,
ongoing native and extra mutation, no extra memory cost and a single
ending-energy sensor. Run all 32 fresh seeds `3810000011 + 10007 * i`
for i from 0 to 31. Exclude the earlier development key 1050000013.
Never replace failures or adjust parameters after opening this panel.
Technical retries must use identical inputs.

## Site hazard

Instead of independent even and odd series with fixed block lengths, each
site has a random process. Draw two independent uniform ten-bit thresholds.
For each subsequent tick independently take a fresh uniform threshold
with probability 4/32, copy the previous threshold with probability 1/32
or copy the threshold two steps back with probability 27/32. Every tick,
including a tick with no occupant, counts. The first 128 site thresholds
precede tick zero. The same threshold process continues through the shock.
Spoilage occurs below 144 during 24 windows of 2,400 ticks and below 384
during four windows of 3,600 ticks. The stationary marginal is uniform.
Within a fixed-risk segment, idealized stationary correlation is 0.20 at
lag one and 0.85 at lag two. A one-step copy connects opposite parities.
This is a designed variable-duration process favoring lag two.

Use the same founders and site schedule for both arms. In **masked**, clear
the contribution of native feature 14 (absolute tick parity) for every
founder and child without changing either inherited allele. In **clock**,
leave this input unchanged. The native UID parity, age bins, endogenous
rhythms and other environmental traces remain possible clues. Masking one
input does not remove all ways to track time. Check all packed policy
coefficients at each measurement. The test removes the direct clock signal
and measures access to history in the new timing regime. It cannot measure
a causal effect of the change in hazard law relative to the old site model.

## Controls and decisions

The intact run continues from its founders through tick 72,000 unless
extinct. At 57,600, fork a copy of each arm that can score with only the
last two balances, repeating the earlier of them in older positions
(short). For masked, run three more copies. Zero starts reconstruction at
zero and replays only the latest two actual observations. Third replaces
only the third balance with the second. Fourth replaces only the fourth
with the third. Change scoring only. Leave actual updates and all subsequent
births, deaths and mutation active. Keep empty scheduled rows on extinction.
Apply the [growth probes](../growth/PLAN.md) at the age-three balance.
Report signed gathering response averaged over origins, calculating
(gather after gain only minus gather after loss only) / eligible probes in
each origin over the last three mild windows pooled. Empty denominators
contribute zero. Report probe counts. A probe is a sensitivity test.

Use two-sided exact sign tests dropping ties and adjust by seven using
Bonferroni. Each comparison uses whole origins as the units. Require
positive direction and adjusted p below 0.05 for a positive claim.

1. Masked survival minus masked short survival.
2. Masked survival minus masked zero survival.
3. Masked survival minus masked third survival.
4. Masked signed response against zero.
5. Masked fourth survival minus masked third survival.
6. Clock survival minus clock short survival.
7. Clock survival minus masked survival.

Require 1–4 together for useful access beyond two balances in the masked
arm. Separately require 5 to support timing specificity. Interpreting 5
requires caution because a shorter network is insensitive to the fourth
intervention. Failure to detect a clock effect does not establish
equivalence. The outcome concerns these prepared populations.

## Reproduction

Use Python 3.10+ and a C++20 g++ on little-endian Linux. From the repository
root, supply fresh paths for new runs. The solo command simulates one intact
trajectory from its seed without alternative futures.

```bash
a=examples/research/duet/experience/aperiodic
python3 "$a/study.py" panel.csv --jobs 2 > effects.csv
python3 "$a/study.py" panel.csv --check > checked.csv
python3 "$a/study.py" one.csv --one 0
```
