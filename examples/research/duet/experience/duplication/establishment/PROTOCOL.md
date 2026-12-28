# Establishing a second breeding cohort

28 December 2026. A CPU-only exploratory follow-up to the
[relative study](../relative/PROTOCOL.md). Before designing this
test we knew that 181 of 256 copy worlds had died by 2,400, 179 of
the 181 had offspring and no nonzero signed copy had been placed in
those lost worlds. Median extinction was step 680 and median birth
count 23 among the 181. We knew 60 of 256 survived to 4,800. The
[earlier opening study](../../opening/LONG_RESULTS.md) already tested
whether to admit gathering parents at all. Retain the same admission
schedule here. Investigate how far the first offspring progressed,
including after their original parents died.

## Two conditions, all keys

Use every one of the 256 copy-arm keys 2936001787 + 5531 i in
the published order. No substitutions. Play from initialization
to 4,800 or extinction. Use one CPU process at a time. Stop at
4,800. No later challenge or founder replacement.

1. Copy reproduces the standard S2400 schedule. Require both parents
   to have 60 energy after the action, before mating.
2. Open at 54 instead of 60 only for decisions 1–512. This drops
   the balance requirement by one large successful gather net of
   action cost. Restore 60 starting with decision 513. A newborn
   still needs to earn 24 above its initial 30 to become eligible
   in that interval. Both parents still pay 15 and the child gets
   30. Founders, memory, fees, mortality, food and hazards, all
   policy and mutation draws and subsequent mating rules stay
   unchanged. The intervention also affects descendants alive
   within these 512 decisions. This makes early mating easier
   and supplies no direct payoff, sensor or policy.

Both groups allow gather or rest through decision 2,400 and only rest
from decision 2,401. Neither condition changes the actions themselves.
Compare survival at decision 4,800 as the sole primary endpoint in
these reused origins. Report wins, losses, ties and a two-sided exact
paired sign test without adjustment. This is exploratory. The other
comparisons describe mechanisms and the timing of divergence. Earlier
survival alone cannot establish improved later fitness or learning.

## Diagnostics

Trace each living agent's opportunities at the actual mate selector
after movement, action costs, food and mortality. Classify each
life by the highest step ever reached through the observation window.

1. Own balance reaches the current threshold.
2. While funded, an opposite-sex neighbor is adjacent.
3. Both are simultaneously funded.
4. Both actions are allowed.
5. The agents actually choose one another.
6. They actually produce offspring.

Keep the count that never reached step 1. Count all 256 original
agents and everyone born by step 512 separately. All members of both
cohorts must finish their natural lives within 1,024 decisions.
Also count all offspring born through 2,400 with their opportunities
observed through 2,400. Living agents in this last census can be
right-censored. For those who never reached threshold, inspect
gathering, food, attempted movement, rest and peak balance. Partition
deaths in order by energy, health, then age and report overlaps.
A death condition says what ran out, not what would have rescued it.

Record births by parental actions and founder status, reproductive
generations, first and last births, age-cohort replacement and
population composition around the closing gate. Classify the
birth-free tail ending at extinction or step 2,400 by the last
population mating opportunity on each decision. Count cases in which
the standard history had a neighboring, action-compatible pair that
would meet 54 but not 60 in the first 512 steps. Compare against
actual additional early births. An extra physically possible pairing
is not necessarily the pair selected by the engine.

Require all baseline 512-step prefix digests and both archived early
censuses. Check all available counters and endpoint digests for every
baseline that died by 4,800. Confirm cohort, birth and death
conservation. Run the independent alternate CPU build on both arms
for every 16th key starting at 0 plus the final key, preserving every
disagreement. Verify both conditions retain identical initial states.

## Supplemental check, added after launching the panel

The published relative-arm summary listed 75 surviving keys for all
four rules at 2,400. Compare the actual keys and archived early
histories. Report matching 512-step prefix and extinction state
hashes, counts of deaths before effective copy placement, and
whether motor transfer occurred in these histories. This is a
descriptive analysis of the existing panel. The paired CPU assignment
and endpoint above are unchanged.
