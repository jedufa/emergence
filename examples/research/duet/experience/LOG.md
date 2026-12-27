# Internal memory in W32 foragers

**Continuation** · [Growing memory from zero and tracing a survival-changing mutation](GROWING.md) covers native founders, exact replays and the follow-up studies.

This log continues the [earlier series](../WORKLOG.md). The goal was to
explain why maximizing reproduction looked so much easier than developing
new behavior. We removed the supplied prior reading, required every
generation to earn its way to reproduction, and checked where the new
response helped and where it hurt.

## What worked

Each of 256 initial agents has a native seven-action policy. To it we
added two blank units which receive **one number after a completed tick**,
the agent's own ending energy. No working state passes to children.
A signed weight can store a level in one unit. An inherited ordering can
permit one link to the other unit. With opposing signs, that unit can
compute the change from the previous level. Motor weights decide what it
does to the seven scores. Neither a desired answer nor a bonus for the
calculation is in the simulation. We supplied a small architecture that
makes this calculation accessible, an unpriced sensor and unpriced storage.
The native policy still senses coarse energy, time, age and ecological
features. These additions run in a CPU study, outside the default
engine and the separate GPU campaign.

**Use the strict condition to study acquisition.** The source starts every
founder and child at 30, sets both copies of the initial native gathering
cutoff to 64 and requires both parents to hold 60. Each parent pays 15.
Only the first payment necessarily requires gaining 30. Give each site a
staggered eight-tick hazard block. Use risk 144 per 1,024 during 57,600
ticks of evolution, then 384 during the challenge. Keep both mutations,
local divisor-four waste exchange and symmetric jungle on. Rank the units
by inherited alleles, clip the internal values at ±1,023 and read their
signs with gain 96. A raw level is sufficient in this design.

* **Transfer.** All 96 sources lived. Survival under risk 384 rose from
  8 to 78 of 96 in matched fresh hosts after longer training. No early
  success was lost. Duplicating the latest reading at scoring left zero
  surviving hosts. The independent first-payment observer found at least
  30 net gain in each of 7,764,140 within-window source first payments by
  newborns. See [measurements and limits](independent/RESULTS.md).
* **Mechanism.** In [the same 96 transfers](selection/MERIT.md), blocking
  comparison only after a nonempty harvest left zero survivors. Blocking
  it only after the other actions left 80. Four silent versions followed
  the same family histories. When switched on in place of the selected
  circuit they yielded 6, 8, 8 and 11 surviving hosts. Shuffling the
  actual selected circuits among founders showed no resolved impairment.
  Every one-tick host failed, even with timing intact. The severe exposure
  leaves no basis here for comparing viable alternatives at one tick.
* **Independent alternative.** The [two-threshold controller](memory/THRESHOLD.md)
  had the same training time to evolve from scratch, access to the
  current energy level and mutable offsets around eligibility. All 96
  training populations lived. Four survived the first 1,800 host ticks.
  None lived to 7,200. This is one alternative, not a proof of necessity
  against every possible controller.
* **Continuous change.** In a separate set of 96 worlds, keep positions,
  balances, population, sites and clocks. After the later risk increase,
  72 survived an additional 14,400 ticks. None did so with timing blocked
  or after the earlier shock. At the lower risk **all 96** survived with
  and without timing. Blocking it produced **1,691 more** late breeders
  per origin. See [all four branches and the early test](memory/UNBROKEN.md).
* **What birth counts conceal.** In both full-earning panels, the high
  birth counts towards the end of training usually belonged to populations
  that subsequently failed. A screen at tick 14,400 requiring a majority
  of comparison carriers would have lost 67 of 78 later transfers and
  64 of 72 later in-place successes. These are [retrospective diagnostics](independent/SIGNALS.md).
  They explain why stopping early or selecting the fastest breeders can
  be misleading in this ecology.
* **Competition.** In a different, earlier economy, rare evolved circuit
  copies started at 6.25%. Keeping the chance of spoiled food fixed while
  changing persistence gave mean endpoint shares of 2.45% at one tick,
  44.74% at eight and 31.80% at 32. The 80 recipients stayed alive.
  [Chromosome competition](contest/RESULTS.md) and [genealogy](origin/RESULTS.md)
  separate spread, parenthood and transmission. The first carrier's
  family sometimes reached a successful host. Its original circuit
  chromosome strands never did in the 96 traced histories.

## Why these choices

The [founding audit](founding/RESULTS.md) found an absolute barrier in one
configuration. Starting everyone at 30 with a gathering cutoff of 32 and
requiring 60 gave no births. No new inherited mutation could then rescue
the policy. Large reserves in the founders disguised the problem. Across
30,026 of their direct children only one became a parent. Raising the
cutoff restored early reproduction but left a second problem, survival
long enough for useful variants to spread. This diagnosis is confined to the tested policies and costs.

The [first ordered study](memory/ACQUIRED.md) gave 52 ordinary transfers
and 45 strict ongoing transfers in 96 starts. The majority claims failed.
Extending the same histories to 57,600 ticks saved the transfer ability of
all 28 living donors that had failed the ordinary test. The 16 lost donors
never returned. A [three-schedule study](memory/ESTABLISH.md) then tested
those early losses on new starts. At the same mean risk, constant 216
gave 95 surviving transfers against 72 after an initial 128 followed by 224.
Each ended at 384, with 60 required during transfer. Evolution here still
used 31 and native founder reserves. In the [fresh replication](memory/EDGE.md), 90 of 96 intact hosts
survived and zero did so with timing blocked. All 90 living donors
transferred. Early survival at risk 216 exceeded 224 by seven worlds,
but the adjusted interval included zero. There is no demonstrated optimum
or sharp boundary between those two settings.

Other mechanisms were fragile. [Integer weights](memory/FLEXIBLE.md)
gave 96 surviving sources but five ordinary transfers. The unrestricted
raw circuit can implement either [direct storage or cancelling feedback](memory/ANATOMY.md)
and yet [often failed](selection/RESULTS.md). In the older two-reading
economy circuit mutation reduced long-run host survival by 24.5 percentage
points on average. [Restoring neighbors](rescue/README.md) helped relative
to scattering. Creating more compatible pairs increased early births
without a resolved advantage in long-run survival.

## Sequence of tests and decisions

The table gives the commits that fixed the runs. Work overlapped. We
chose later questions using earlier outcomes, including interim observations
identified in each plan. Replay, channel reconstruction, schedule choice,
and the diagnostic ranking are not independent replications.

| Commit | Question and protocol | Action and result |
| --- | --- | --- |
| [23a4bd7](https://github.com/jedufa/emergence/commit/23a4bd7dd9298d580a8252643b5a1fce9afef268) | [Why did strict hosts fail?](erosion/PLAN.md) | Separate both mutation streams over 36,000 ticks. [Results](erosion/README.md) |
| [a7a1872](https://github.com/jedufa/emergence/commit/a7a187257d591c8829fec8c12234cebfe1d210c7) | [One level per tick](memory/PLAN.md) | Remove supplied history, count actual comparisons and intervene at scoring. [Results](memory/ACQUIRED.md) |
| [a7a1872](https://github.com/jedufa/emergence/commit/a7a187257d591c8829fec8c12234cebfe1d210c7) | [Can the first generation pay?](founding/PLAN.md) | Vary starting reserves and gathering policy separately from the parental fee. [Results](founding/RESULTS.md) |
| [979ed1d](https://github.com/jedufa/emergence/commit/979ed1d4f7adbe39a0d479c3dadd2d34e32e4675) | [Does coarse sensing suffice?](internal/PLAN.md) | Try ternary units with binned energy and probe live actions. [Results](internal/RESULTS.md) |
| [d218fe6](https://github.com/jedufa/emergence/commit/d218fe612ec6aae4e45d22c9fcd544afc1490c97) | [How much does architecture matter?](memory/FLEXIBLE_PLAN.md) | Match eight models on the same origin pairs. [Results](memory/FLEXIBLE.md) |
| [75b93d5](https://github.com/jedufa/emergence/commit/75b93d56c6bf39e6ef31717292c268cc4b46753c) | [Would more time help?](memory/DURATION_PLAN.md) | Continue the same 96 sources and repeat in the original host keys. [Results](memory/DURATION.md) |
| [934506d](https://github.com/jedufa/emergence/commit/934506dc72e81ee338ead15983cd1af5346fbd95) | [What actually spreads?](contest/PLAN.md) | Introduce rare evolved chromosomes into matched resident populations. [Results](contest/RESULTS.md) |
| [3ff920f](https://github.com/jedufa/emergence/commit/3ff920fe4bb587382c5fd78f67e76b953b76a530) | [Where did it come from?](origin/PLAN.md) | Trace physical copies forward and check them backwards. [Results](origin/RESULTS.md) |
| [6878a47](https://github.com/jedufa/emergence/commit/6878a47ff5e7ed2153454566e65ccf95b6a83dc7) | [Selection or inherited drift?](selection/PLAN.md) | Track unexpressed networks on the actual family tree. [Results](selection/RESULTS.md) |
| [d083b0b](https://github.com/jedufa/emergence/commit/d083b0b17e5475013488db24fb0aa42b2cb6efa3) | [What did unrestricted circuits compute?](memory/ANATOMY_PLAN.md) | Enumerate all signed pairs of units and replay actual decisions. [Results](memory/ANATOMY.md) |
| [82638de](https://github.com/jedufa/emergence/commit/82638de90115b0da79d60781515f1e0621ea580a) | [Does transfer itself rescue them?](memory/INPLACE_PLAN.md) | Change conditions in place and preserve population and site histories. [Results](memory/INPLACE.md) |
| [a41aafb](https://github.com/jedufa/emergence/commit/a41aafbca39609b9b056ca3485a9868106fc2680) | [Can every generation earn the reserve?](independent/PLAN.md) | Use the strict 30-to-60 rule in all phases and test early and late transfer. [Results](independent/RESULTS.md) |
| [9dd11e0](https://github.com/jedufa/emergence/commit/9dd11e02b0e7745e2399a48d0dfbed1976541c6f) | [Can we reduce early losses?](memory/ESTABLISH_PLAN.md) | Compare three schedules, including two matched on mean risk. [Results](memory/ESTABLISH.md) |
| [299c713](https://github.com/jedufa/emergence/commit/299c713139130921368c95886ba073ac94bf4136) | [Do individuals need more neighbors, food or energy?](rescue/PLAN.md) | Change placement, site fields and reserves separately in the living population. [Results](rescue/README.md) |
| [971189e](https://github.com/jedufa/emergence/commit/971189e0038a6e398e2ab12239749279f4bea929) | [Can one uninterrupted world do it?](memory/UNBROKEN_PLAN.md) | Combine strict founding, ongoing mutation and changing risk without a transplant. [Results](memory/UNBROKEN.md) |
| [46b9adc](https://github.com/jedufa/emergence/commit/46b9adcb2da7b1a125a55b87be19da015feae8a1) | [What do the selected circuits contribute?](selection/MERIT_PLAN.md) | Follow the same pedigree, reassign circuits and intervene only after harvest. [Results](selection/MERIT.md) |
| [834104f](https://github.com/jedufa/emergence/commit/834104f6956e462b0732b1c88be535b9b16d30fb) | [Could the latest balance alone work?](memory/THRESHOLD_PLAN.md) | Give a separate two-threshold controller the entire training period. [Results](memory/THRESHOLD.md) |
| [15613a5](https://github.com/jedufa/emergence/commit/15613a503546ea38089433b35edf113d1679b680) | [Will constant 216 replicate?](memory/EDGE_PLAN.md) | Check late transfer and compare early losses with 224 on new keys. [Results](memory/EDGE.md) |

## How the evidence was counted

Ten new cohorts of 96 distinct starting worlds gave **960 origins**.
Eight cohorts have one paired host seed each. The two in-place studies
have no host key. The 1,728 source and host keys were checked for
collisions across these cohorts. The 80 contest recipients are new
worlds with reused donors. Two studies revisit the preceding moderate
panel. More than one intervention, checkpoint or host can belong to
the same origin. The 960 cannot be used as the denominator of a single
success rate. Pilot origins are excluded. The 16 contrast tables contain
255 comparisons. These include related effects with the same underlying
trajectories and multiple controls. They cannot be treated as independent
tests of one claim.

Intervals resample whole origins, retaining all paired branches, including
extinctions. The family corrections cover the contrasts named in each
plan. They do not correct across the adaptive sequence of studies. At
zero discordances the paired bootstrap can give an interval of zero
width. This does not imply a deterministic result across future seeds.
In the ordered sign-readout architecture, duplicating the current level
and suppressing the comparison can be equivalent. Their agreement
checks the implementation. It does not provide two independent lines of
evidence. A reported breeder was born and paid to reproduce in the same
measurement interval. Cross-boundary first payments are excluded and
the lengths of the intervals matter. No computational overhead for
sensing or remembering was charged to an individual. The mutations field
in the single-reading tables records realized circuit allele changes. It
does not count all native mutations.

### Engineering checks

During review we found that an absent recipient could display the
extinct donor's final demographic counters if the donor died in its
last interval. [7dc8827](https://github.com/jedufa/emergence/commit/7dc8827b5df824336b05f38ecf59dcf49fceff43)
uses empty counts in that case. No such leaked birth, breeder or mutation
count occurred in the scored intervals checked by [the verifier](verify_memory.py).
The change affects reporting only. We also fixed imports that selected
the wrong module when several experiment directories ran in the same
test process. During archive testing the update-count check read the
label s1 as a new fork because it ended in 1. It now associates the
measurement with s1_start, the first window of that same silent host.
A regression fixture covers the case where that host was already extinct.
The simulator and estimates did not change. The [reproduction guide](../REPRODUCE.md) includes the
evidence checks and a one-origin replay.

The strongest limitation is structural. With positive raw energy and
sign-clipped outputs, most combinations of two signed levels have a
constant sign. Opposing signs offer an especially accessible way to
change behavior. The unrestricted and coarse controls help assess this
choice, but neither licenses an inference about arbitrary sensors or
architectures.

The Python 3.14.11 checks cover 355 distinct focused tests. The main
run passed 350, four further reader and replication tests passed, and
the extra branch-label regression passed alongside four previous tests.
The representative CPU suite gave 398 passes, one skip, two historical
exclusions and three expected failures for a missing historical runtime
artifact. Some tests overlap. Neither suite establishes GPU parity.

The offline reader was checked against all 384 recorded challenges
and 2,400 source checkpoints with a Node test using a minimal DOM.
A working local Chromium executable was unavailable for a rendering
check. The reader is optional. The CSVs and Python tools stand alone.

## Next work plan

1. **Make the last harvest misleading.** In a pilot tune two environments
   with the same marginal hazard and viable populations, one persistent
   and one negatively correlated. First verify that both allow a
   current-level control to reproduce. Then freeze independent seeds and
   switch sign twice in the same world. Measure the live gather decision,
   time to reversal and recovery, transfer with cleared state and physical
   chromosome histories. A failure to reverse despite viable controls
   would limit the result to one favored computation.
2. **Test a real cost of memory.** Charge matched small costs for active
   state or sensing. Include an identical debit in a control lacking
   access to the prior reading. Pair direct competitions with survival
   in isolation. Keep failed sources and zero-activity windows. Compare
   a further independently evolved policy with access to instantaneous
   site features. Avoid turning a genotype census into an explicit reward.
3. **Isolate social effects from food placement.** In the same evolving
   populations, preserve occupancy while changing partner assignment and
   separately preserve total food while moving it relative to the group.
   Follow actual offspring and physical inheritance. Immediate contact or
   more births alone would be insufficient evidence for cooperation.
4. **Scale only after replay.** For GPU work, reproduce stage counts,
   scored actions, energy payments, mutations, chromosome choices, and
   restored continuation for these interventions against the serial
   reference first. Keep the existing warning campaign at its own revision.
   Its [balanced readout](../../week/SNAPSHOT.md) addresses another question.

The demonstrated change is a heritable one-step comparison that alters
behavior and persistence. More general learning, new sensing modalities,
cooperation and open-ended increases in complexity remain unestablished.
