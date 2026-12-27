# Can arbitrary independent policies survive after the mating window closes?

This is a new test motivated by the [short screen](PLAN.md) at
30b043d. We inspected its first 105 matched starts while designing this
follow-up. At 4,800 ticks, independent random matrices had 0/105
survivors under ordinary rules, 13/105 after a 512-tick opportunity and
30/105 after a 2,400-tick opportunity. The opening and threshold are
therefore selected by earlier outcomes. No outcome from this new panel
has been seen. The screen does not contribute to any new denominator.

## Four histories per origin

Take all 256 seeds 4130000069 + 10477*i, i from 0 to 255. No reseeding,
adaptive stopping, observer feedback or exclusion of extinct starts.
Use the screen's independent matrix setup for all founders, native
positions, native traits, energy 30, empty additional loci, clock parity
masked and standard growth and mutation. Both homologs carry the same
random founder matrix. No designed rest/gather policy, no planting two
copies in neighboring founders. The seven action channels compete with
the native first-maximum tie rule. Identity, age and ordinary site and
body inputs remain, including the association of identity parity with
founder sex. The experiment supplies the ecology, starting distribution,
energy sensor and available mutations.

Cross two factors.

1. Rest-only eligibility throughout (0) or allow gather as well as rest
   on each parent's own action for ticks 1–2,400 (2400). All other
   requirements, movement, depletion, damage, energetic gains, costs,
   parent contributions, UID rules, inherited weights and birth sites
   continue unchanged. Parents need 60 and pay 15 each. No founder can
   live past step 512. The 4,800 observation requires natural rest-only
   births after the opportunity ends.
2. Personal (P) or shared (S) charges for the first 57,600 ticks. Width w
   generates a debit with probability w/128 per agent per decision.
   Reassign the current bill uniformly without replacement in the shared
   group, as in [the earlier study](../upkeep/PLAN.md). After 57,600 all
   agents pay personally throughout the high-risk challenge. Keep all
   agents, memory, resources and absolute time.

Mild risk 144/1024 for 24 intervals of 2,400 steps each on the interleaved
schedule. Then risk 384/1024 for four intervals of 3,600 through 72,000.
Run the intact history and two private copies from the risk increase.
In the first, keep the latest two observed balances and repeat the older
one to fill missing history when scoring. In the second, replace just
the third balance with the second. Keep payment and mutation active.
No altered history feeds into the original. Each copy may die.
Retain zeros for extinct histories. A stopped clock records no more ticks.

## Twelve paired decisions

Use exact two-sided sign tests, deleting ties and multiplying p by 12.
A positive contrast and adjusted p below 0.05 are both required.
One seed is a replication unit. Retain all 256 origins in each contrast.

* 2400 minus 0 survival at each of 4,800, 57,600 and 72,000 separately
  for P and S (six tests). Require both early endpoints to claim
  persistent establishment for that price and all three to claim
  improvement extending through the challenge.
* S2400 minus P2400 survival at each of 57,600 and 72,000 (two tests).
  These test the entire history of paying for storage. No isolation
  of an individual mediator or equating costs across divergent worlds.
* Intact minus restricted survival at 72,000 separately for each copy
  within each 2400 group (four tests). Require both tests to establish
  dependence on longer history for surviving populations at that price.

Report the first birth and nonfounder counts, natural mating after
closure, all survival denominators, yields conditional on reaching the
challenge, and [the flag](../aperiodic/DURATION_RESULTS.md) at a signed
gain-only response of at least 0.25 over the last three mild windows.
The open window records gathered energy even for parents. Ordinary
gain probes do not count a gathering parent who also paid 15 as having
a pure food change. Never compare those early probe fractions as if
the eligible samples were matched. The late flag is descriptive.

## One individual history without branches

Take the first P2400 survivor in seed order if possible, otherwise the
first S2400 survivor. If neither survives, take the first P2400 still
alive at 57,600, then S2400, then the first P2400. Require exact replay
of the 24 mild windows and all four intact challenge windows without
copies, starting from the initial seed. Compare to the second eligibility
implementation. Record the founder ancestry of the population and
the first memory addition, deep path and actual contributions. This
selected example cannot estimate prevalence. Report any failure of the
choice or memory criteria, even if a different world looks better.
