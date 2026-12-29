# Did potential private strand combinations occur during challenge?

Exploratory test motivated by the [entry census](data/latent/README.md)
and [observed noncarrier matings](data/segregation/README.md).
The original challenge outcomes were already known. Include every rapid
scattered expansion entrant with zero [first-two-row directional
comparators](COMPARATOR.md) at tick 57,600, regardless of latent status
or survival. Preserve all 2,048 assigned origins as the outer denominator.
Exclude static placements from this replay. No founder allocation or
change to selection.

## Replay

From each verified original stage-three checkpoint, replay the ordinary
14,400-tick challenge or extinction with rate eight, pressure 384,
individual billing, intact scores, normal reproduction and frozen mutation.
Verify corresponding prefix and checkpoint identities, entry and endpoint
frame and history digests, physical counters and final checkpoint digest.
Run two CPU builds. Require identical birth, death and census records.
Keep individual records private.

At every birth verify the actual parent and strand draws and unchanged
copies. Independently reconstruct the directional class from private
alleles. Any edit or duplication is an error. For each realized mating of
two noncarriers count directional combinations among the four choices and
whether the actual choice produced a carrier. Include matings with no
successful choice. Distinguish births with one or two directional parents.
Trace each transmitted strand back to its actual entry owner. A successful
combination can descend from one entry individual if a strand propagated
through separate descendants. Such cases need not have been available in
a pair of distinct entry individuals. Test this directly.

## Readout

For each entrant, report challenge births, potential and realized
directional births, parent types, first and last presence, peak count,
ticks with any carrier, longest uninterrupted presence, and the terminal
count. Use one-based completed challenge ticks, zero if never present.
Also count carrier decisions and offspring from carrier parents. Group
by whether a compatible pair existed at entry. Report failed and empty
cases. A compatible pairing alone establishes neither spatial proximity nor mating
eligibility. Acquisition without mutation could reflect assortment,
segregation and the changing population. Descriptive exposure is not a
claim of benefit, persistence, independent samples or learning.
