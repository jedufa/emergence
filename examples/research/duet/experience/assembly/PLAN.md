# Can random founders establish ordinary mating without new mutations?

27 December 2026. This follows the [opening screen](../opening/PLAN.md),
whose 2,400-step rule was chosen after seeing results. Among independent
random founders, 66/256 worlds survived to 4,800 with that rule and 1/256
without. None of the 129 populations with births but no rest/rest birth
during the opening survived to 4,800. Those observations cannot distinguish
sorting of existing policies, reshuffling inherited alleles, and mutation.
No results from the new seeds have been inspected.

## Fixed design

Use all 256 fresh seeds 4180000033 + 11027 × i, i from 0 to 255. Keep the
independent founder setup and all other rules of the screen. Each of the
256 founders gets its own random matrix for seven actions, copied to both
homologs. Keep native initial position and traits, 30 energy, tick parity
masked, no added units, six-unit ceiling, owner charges of 1/128 per unit,
interleaved risk 144/1024, minimum 60, transfers of 15 per parent and 30 to
the child. Through step 2,400 allow rest or gather by each parent. From
2,401 to 4,800 require rest by both. Continue absolute time, ecosystem,
working state, births and deaths without replacement, intervention on
actions or feedback from observations. Count every extinction.

Use the following nine histories for each seed. A native edit changes a
policy or trait allele. Extra edits include circuit resizing and point
mutation. Keep the standard rates whenever active. No agent starts with
extra loci. When extra editing never operates the controller remains
empty and incurs no bill. Stopping edits later preserves transmission and
billing of existing units.

| Arm | Native inheritance | Native edits | Extra edits |
| --- | --- | --- | --- |
| founder | One intact founder policy per child | None | None |
| whole | One whole homolog from each parent | None | None |
| mix | One homolog per block per parent | None | None |
| linked | As whole | Throughout | Throughout |
| native | As mix | Throughout | None |
| memory | As mix | None | Throughout |
| early | As mix | Opening only | Opening only |
| late | As mix | After opening | After opening |
| full | As mix | Throughout | Throughout |

In whole and linked, use the native whole-copy flag and clear the block
recombination flag. Each parent still passes a randomly selected homolog.
The ordinary mix uses independent choices across the 16 eight-locus blocks,
including the two trait blocks. Extra strands always segregate separately.
In founder, keep whole-copy trait transmission unchanged but draw one of
the two actual parents by an independent fair bit at each birth. Copy that
parent’s intact policy to both child homologs. Preserve both parent IDs,
sex, resources and all spatial requirements. This allows sorting of the
starting policies but precludes novel policy combinations. Trait pairs and
environments can still change. The comparison with whole changes policy
inheritance, dominance and its linkage to traits together. No arm freezes
natural selection or drift.

## What counts

Report per seed, arm and interval the first rest/rest birth and counts
by number of gathering parents, rest/rest births with two nonfounders,
number of births with both parents born **after closure**, distinct
post-closure children becoming parents, population and survival. Track
actual native edits, extra edits, inherited policy mixing and charges.
Verify that every ordinary birth after closure has two nonfounder parents
and that surviving to 4,800 requires later generations from those births.
A surviving founder run is a witness for policy sorting without a novel
policy. A surviving mix run is a witness for sufficiency of standing
variation in this setup. Neither demonstrates a population advantage.

Use two correlated binary outcomes, each scored once per seed.

1. At least one birth to two parents themselves born after closure.
2. At least one agent alive at 4,800.

For each outcome, test these ten ordered differences. Predict a higher
rate for the first arm in each pair.

* whole over founder, mix over whole, full over linked
* full over mix, native over mix, memory over mix
* full over native, full over memory
* full over late, full over early

Use exact two-sided paired sign tests dropping ties. Multiply each p by
20, capped at 1. Require both adjusted p below 0.05 and the predicted
direction at both endpoints for an advantage. Report losses, ties and
opposite effects too. Similar rates do not establish equivalence. A gain
from edits includes all later changes in ecology, birth opportunities
and charges. Summarize the fate of runs with and without a rest/rest birth
in the opening descriptively. No use of the indicator to choose parents,
continue runs or reject origins.

## Checks

Replay the original independent 2,400-step screen under full for a fixed
subset (every 16th origin starting at index zero). Match its native and
memory prefix digest, birth observations and all original window fields.
For new origins require full and early to match at 2,400 and late and mix
to match there, including the native and inherited controller state.
Check the selected inheritance and native editing rule against every
child. At fresh indices 0,32,…,224 repeat all arms with an alternate
implementation of mating eligibility and a second compiler setting.
Keep both intervals even after extinction. Repeat technical failures on
identical inputs. This tests early establishment only, with a designed
opportunity to reproduce. No test of long-term survival or learning.
