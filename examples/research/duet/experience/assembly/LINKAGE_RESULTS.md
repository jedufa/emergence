# A second test of what the founders brought with them

**50 of 256 populations survived with ordinary block inheritance and
14 survived with whole homologs.** All mutations were off. No agent had
any added memory. Recombining existing alleles changed the probability
of establishment. In a surviving world it changed an actual choice from
gather to rest compared with every intact alternative from the same
two progenitors.

This repeats the [first comparison](RESULTS.md), which gave 37 versus
three survivors, on different seeds. Both studies used a designed
mating opportunity and independent random action policies. Neither
tests the unmodified CUDA experiment, long-term evolution or learning.

## Independent comparison

[Plan](LINKAGE.md) at 371faf7. Each row uses the same 256 fresh origins,
all counted even if they died before the mating rule changed. Newborns
take two policy copies. One comes from each parent. A whole copy may
already have different values from the parent’s expressed policy.
A block treatment can also combine parts of that parent’s two copies.

| Rule | Rest/rest birth to two nonfounders by 2,400 | Alive at 2,400 | Ordinary birth | Birth to two post-closure parents | Alive at 4,800 |
| --- | ---: | ---: | ---: | ---: | ---: |
| whole · policy and traits together | 70 | 58 | 51 | 39 | 14 |
| split · intact policy and traits separately | 96 | 81 | 70 | 61 | 29 |
| weights · 14 policy blocks and intact traits | 87 | 78 | 72 | 66 | 50 |
| bodies · intact policy and two trait blocks | 96 | 81 | 70 | 61 | 29 |
| mix · all 16 blocks independently | 87 | 78 | 72 | 66 | 50 |

Each result below shows paired wins, losses and ties for the first arm
and the exact two-sided sign p value adjusted for 12 comparisons.

| Predicted advantage | Birth to two post-closure parents | Survival to 4,800 |
| --- | ---: | ---: |
| mix over whole | 48/21/187 · 0.0186 | 41/5/210 · 0.000000529 |
| split over whole | 39/17/200 · 0.0547 | 22/7/227 · 0.0976 |
| weights over split | 33/28/195 · 1 | 31/10/215 · 0.0174 |
| mix over bodies | 33/28/195 · 1 | 31/10/215 · 0.0174 |
| bodies over split | 0/0/256 · 1 | 0/0/256 · 1 |
| mix over weights | 0/0/256 · 1 | 0/0/256 · 1 |

Only mix versus whole passed both tests. The survival advantage was
14.06 percentage points. Separating intact policy and trait copies from
one another missed both tests. Reassorting policy blocks separately
while maintaining trait segregation improved survival in the planned
comparison, but failed the accompanying birth test.

## A limitation of our original design

We expected two trait blocks to represent independently functioning
parts. At 67 origins, repeated counts prompted an audit. The serial
engine stores and expresses 16 traits. Mating, movement, uptake, two
kinds of resistance and lifespan use only traits 0, 1, 2, 3, 4 and 6.
They all lie in the same eight-locus block. The second block is inherited
and recorded but unused by those rules. The controller and site update
read no additional trait loci. This does not imply the remaining loci
are unimportant in other engine configurations.

Consequently, bodies and split must behave identically here. So must
mix and weights. For both comparisons **every measured quantity and
every private decision matched at all 256 origins**. The state and
prefix digests changed in 251 pairs out of 256 in each comparison.
The hashes include the stored genetic bytes. This is a useful check on
the implementation. It also means the policy comparison appears twice
in the table, with no second independent corroboration. We retained the
original correction and launched a [separate follow-up](ACTIVE.md)
on the active traits.

## When did the opportunity to recombine matter?

[Timing plan](WHEN.md) at 626aabd. The two additional histories share
these same starts. Traits keep the ordinary addresses. A policy can
pass intact or assort across 14 blocks. Each new history matched its
corresponding control through closure, including all recorded states.

| Policy assortment | Birth to two post-closure parents | Survived through 4,800 |
| --- | ---: | ---: |
| Never · bodies | 61 | 29 |
| Only through step 2,400 · before | 68 | 50 |
| Only after 2,400 · after | 61 | 29 |
| Throughout · mix | 66 | 50 |

| Contrast | Birth, wins/losses/ties · adjusted p | Survival, wins/losses/ties · adjusted p |
| --- | ---: | ---: |
| Early, averaging over later treatment | 37/30/189 · 1 | 35/13/208 · 0.0125 |
| Later, averaging over early treatment | 4/7/245 · 1 | 5/5/246 · 1 |
| Early minus later | 36/29/191 · 1 | 33/12/211 · 0.0148 |

There was an 8.20-point average survival advantage for early assortment
and zero net change for late assortment. The six sign tests use one
direction per seed, even when a contrast takes a half step. No timing
contrast passed the required two endpoints. Equal survival totals also
hide changed outcomes. Continuing rather than stopping at closure gave
four gains and four losses. Starting at closure versus never gave one
gain and one loss. Every survivor had a rest/rest birth to two
nonfounders before closure. In mix, 74 of the 78 worlds still alive
at closure already showed that marker.

## A causal test at a single decision

For the first ordinary child whose parents were both born after closure,
score each of those two parents four more times. Keep all current inputs
fixed. Combine one intact policy from each of its own two progenitors.
The native code and an independent Python implementation agree on the
chosen actions. We kept measurements for all origins, including those
without such a child.

| Rule | Qualifying pairs | Parents without an exact intact-copy match | Pairs where at least one parent cannot rest with any intact pair | Of these pairs, population survived |
| --- | ---: | ---: | ---: | ---: |
| whole | 39 | 0 | 0 | 0 |
| split | 61 | 0 | 0 | 0 |
| weights | 66 | 103 | 5 | 3 |
| bodies | 61 | 0 | 0 | 0 |
| mix | 66 | 103 | 5 | 3 |
| before | 68 | 0 | 0 | 0 |
| after | 61 | 63 | 16 | 3 |

In mix, 103 of 132 observed parents had policy strands that no intact
pair could reproduce exactly. Of these only five could not have rested
under any of the four alternatives. After delayed assortment, 18 parents
in 16 pairs could not have rested. The different observed populations
were selected by reaching a qualifying birth. These conditional counts
are descriptive.

In [two complete replays](WITNESS.md), one population survived and the
other went extinct. In the first, agent 6485 had exactly 60 energy and
rest scored 139 against 131 for gathering. Every intact alternative
would gather. The actual choice kept this parent eligible to reproduce.
The test isolates that step. It cannot say what would have happened
had the alternative policy governed the agent’s entire life.
