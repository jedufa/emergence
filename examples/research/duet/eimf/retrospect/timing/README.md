# Did a useful rule arrive at the wrong time?

[Fresh origins](FRESH.md) · [Recurring lost rule](VANISHED.md) · [All findings](../FINDINGS.md)

In the archived [D2 food worlds](../d2/README.md), a family could disappear
even when an inherited change improved its prospects on average. An early
arrival helped families persist, including families given the old decision
table. We found little evidence that the extra value of the tracker itself
was specific to the earlier time.

These are CPU replays of the slow-change, four-row arm. They test an
inherited action rule and family survival. They do not establish learning,
intelligence or a mechanism in another simulator. The original population
always runs untouched. All interventions use isolated copies.

## How to read the comparison

Each donor contributes its first proposed newborn with a tracker rule
absent from its parent. We count the proposal even if a later birth erases
it that tick. A **family** includes the entrant and all living descendants,
even if they mutate. A **continuous tracker line** requires every generation
back to the entrant to express a tracker from birth. It can disappear while
the family thrives. Presence 512 ticks after arrival measures short-term
persistence. The historical cutoff at 65,536 gives each birth a different
amount of time.

The [frozen design](PLAN.md) assigns disjoint donors and recipients before
looking at the new introductions. It revisits known populations. We matched
all 4,608 archived census rows across 1,536 origins by their per-origin
digests. The primary panel had 146 first gains among 512 donors. The
repeat had 67 among 256. At the historical cutoff 13 and 9 still had
family, including 4 and 2 with a continuous tracker line. Two primary
gains arrived too late to observe 512 historical ticks.

### New futures at the actual birth

Keep the recorded placement, then start 32 paired futures from that tick.
In each pair, the only initial change is whether the newborn carries the
edit or its parent's table. Include ordinary mutation and eviction.

- Of 133 primary families that had disappeared by the historical cutoff,
  90 survived more often with the edit, 24 less often, and 19 equally
  often. Across 4,256 paired futures, 445 favored the edit and 167 favored
  the parent. The mean advantage was **6.53 percentage points**.
- Of 58 lost families in the repeat, 40 favored the edit, 8 favored the
  parent and 10 tied. Across 1,856 futures the counts were 189 and 74,
  a mean advantage of **6.20 points**.
- Including families that lost the continuous rule but kept relatives,
  97 of 142 and 46 of 65 favored the edit. These comparisons condition on
  a known loss. A positive estimate from 32 futures can be noisy.

One illustration used the first repeat donor with a settled birth,
complete 512-tick window and no family at cutoff. In **6000256** newborn
146276 at tick 44,106 changed bit 37. After gathering a harmful negative
offer in state 2 and surviving, it would enter state 1 instead of state 3.
The [historical observer](../d2/observer.hpp) found no read of that field
and no change in its choices before displacement 70 ticks later. It had one
child. The three lives in the family were gone by tick 44,282. The fresh
comparison tied at six survivals out of 32 for each version, including two
wins each. A formula can predict a difference that never occurs in a life.

### Earlier and later crowds

Move the same newborn body into an independently evolved recipient at
4,096, 16,384 and 65,536 ticks. Use its recorded slot each time. The
control restores the parent table while keeping the introduction identical.
A silent one-bit control matched the parent's family-presence indicator in
every recipient trial. Introducing and immediately restoring the old
resident reproduced the unchanged world and random streams exactly.

Some recipients were extinct. The complete early and late comparison
includes 131 primary and 66 repeat pairs. In the primary panel the edited
family survived in 2,213 of 4,192 early futures and 1,123 late. The parent
copy went from 1,862 to 779. The repeat went from 1,171 to 522 out of 2,112
for the edited family and from 1,038 to 422 for the parent copy.

- The absolute early advantage was 26.00 points in primary and 30.73 in
  repeat. Restricting to occupied destinations at both times still gave
  24.58 and 30.32 points. This additional check leaves other differences
  in density, competition and population history unresolved.
- The primary quantity subtracts the parent's early advantage from the
  edited family's early advantage. It was **+0.17 points** with a standard
  error of 0.94 in primary and **+1.56 points** with a standard error of
  1.28 in repeat. Removing previously studied donor 7000984 gave +0.19
  points in primary. These estimates leave the proposed extra early benefit
  unresolved.
- At the middle time the edit beat the parent by 8.06 and 7.77 points.
  The independent unit is the origin pair. Standard errors use the sample
  spread of pair means divided by the square root of the pair count.
  Replicates share a crowd. The same stream starts can serve different
  individuals after choices diverge.

The receipt's `independent` section includes every available pair at each
time. One additional primary pair is available only at the early time.
Use `matched_levels` and `primary` for like-for-like early and late comparisons.

## Four births erased before their first decision

The original timing study changes the *entrant's* destination to one other
legal choice. Six primary births had only one legal slot. For 7000984 the
alternative slot 135 spared the entrant. Neither version left family at
cutoff on the recorded streams. Fresh futures gave six edited and four
parent-copy survivals at 512 ticks.

A separate [exhaustive replay](DISPLACEMENT.md) leaves the entrant in its
recorded slot and changes only the destination drawn for the *later
displacer*. In each case the actual draw erased the entrant. All 255 other
destinations spared it through the queue. With the historical streams fixed,
the following counts give edited versus parent-copy kin presence out of 255.

- **6000426** had 137 versus 120 at 512 ticks and 11 versus 3 at cutoff.
  Three alternatives retained a continuous tracker line at cutoff.
- **7000560** had 209 versus 53, then 162 versus 6. Only seven alternatives
  retained an unbroken tracker line at cutoff.
- **7000862** had 49 versus 46, then 28 versus 1. Four retained the line.
  The entrant itself had only one legal destination.
- **7000984** had 147 versus 199, then 99 versus 26. Fifty retained the
  line. The sign of the comparison changed with follow-up time. The
  [previously selected slot 140](../d2/DISPLACEMENT.md) reproduced 256
  relatives, including 124 continuous trackers, and zero parent-copy kin.

These counts exhaust the alternatives to one historical draw in each case.
Each redirection changes which other resident loses its place. The 255
possibilities share a past and random streams. They cannot stand in for
255 independent evolutionary histories.

## Identical action rules can give rise to different descendants

[Pool 6000154](TRANSPLANT.md) was selected because the first tracker of
start 3 was displaced at birth and a later occurrence left 109 continuous
carriers. Place either version in slot 57 at each time. This replaces the
later entrant itself and avoids duplicating it. Both actual newborns had
sign −1 and regime 1. With that body, either edited table left family in
295 of 1,024 fresh futures in the earlier crowd and 152 in the later crowd.
Averaging all four legal bodies gave a late disadvantage of **11.23
points**, contrary to the prediction. The recorded streams instead gave
the actual body zero early kin and 19 late kin after 512 ticks. The two
crowds come from one selected history.

The two original words implement the same action graph from birth. Of
60 possible corresponding single-bit flips, four proposals were rejected
in both encodings and **all 56 legal ones** produced equivalent
paired action graphs. All nine differing bits store successors after a
positive outcome. Some belong to blanks, which can never pay. The rest
belong to offers the two originals refuse. Turning on any of those offers
directly would require flipping action bit 0, 5 or 6, each forbidden from
these starting rows. Two successive accepted flips suffice to expose
a difference. The word and the observable action formula carry different
information about what evolution can reach next.

Across the 8,192 matched crowd, body and fresh-stream combinations, the
two edited versions always agreed on family presence. Their family counts
differed twice. We traced both exceptions **after** seeing the counts.
Both came from the earlier crowd with sign +1. The comparison follows
every decision in both worlds until the first different action.

- In stream **678**, mutations at bits 3 and then 5 changed state 1 from
  taking only negative offers to refusing both, then taking only positive
  offers. The last change made a formerly unused positive-feedback field
  readable. At tick 26,152 both descendants ate a paying positive offer.
  Both gained six energy. Bit 34 sent one to state 2 and the other to
  state 3. At the next tick the first refused a harmful negative offer
  and lost one energy. The other took it and lost ten. Exchanging only
  bit 34 between the **original introduced words** swapped the two final
  family counts from 10 and 22 to 22 and 10. Continuous counts also
  swapped from 8 and 19 to 19 and 8.
- In stream **753**, the lineage changed bits 45, 7 and 6. A paying
  negative offer at tick 26,232 exposed bit 38 and produced states 0
  and 1. The next harmful offer cost ten versus one energy. Swapping
  only bit 38 at introduction exchanged the counts of 15 and 17.
  Neither line still carried an uninterrupted tracker.

These exchanges preserved both original action graphs. The effect needed
later mutations and an opportunity to use the newly accessible field.
The first favorable decision did not guarantee the larger family. Neither
exception estimates the general value of a hidden bit or proves that one
encoding is more evolvable.

## Reproduce the receipts

Use Python 3.10+ and a C++17 compiler named `c++` at the repository root.
Start with `python3 -BS -m examples.research.duet.eimf retrospect timing`
for donor 7000984. Append `--donor 6000256` for the other illustration.
To check its original field access independently, use
`retrospect d2 discover --pool 6000256 --rule tracker --limit 1`.
For complete runs substitute each of these command endings after `retrospect`.

- `timing --panel primary --workers 2 --details`
- `timing --panel repeat --workers 2 --details`
- `displacement --details`
- `transplant --details`

Redirect standard output to a private JSON file. To recheck all bytes,
insert `--verify FILE` immediately after `retrospect` and run the same
command. The timing reader pins both ordered panels. The other readers
pin complete native transcripts. The transplant additionally checks that
the original factorial output is byte-identical after adding the two
traces. Run `python3 -BS -m unittest examples.research.duet.eimf.retrospect.timing.test_timing`
for a shorter check.

The [native driver](trial.cpp) and [reader](source.py) retain the original
source and census pins. Triples in the detailed evidence give living family
size, continuous tracker count and an entrant-alive indicator. Replicate
positions start at zero. Fresh stream seeds for each process are
726171000000000 + 1024 × (donor − 6000000) + 16 × replicate + k, with
k from 1 to 5 for food, placement, mutation, newborn signs and regimes.
The alternative entrant destination uses 88190000000 + donor. The
[transplant protocol](TRANSPLANT.md) uses separate seeds. The historical
stream and the fresh streams are reported separately.
