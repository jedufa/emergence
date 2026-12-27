# Can a copy travel with its own correction?

The [background challenge](BACKGROUND.md) exposed two risks. A
stored twin can stop matching its source when the pairing changes.
Losing a duplicate may leave the original motor weight reduced.
We have seen those challenge results. Here we specify a new assay
before constructing any test crosses.

## Four encodings

Keep the earlier template, signed duplicate and transfer vector t
from the [weight split](SHARE_PLAN.md).

* Stored transfer physically moves t from the original output to a
  duplicate with fixed, signed inputs.
* Relative transfer moves the same t but computes the duplicate
  from the current signed template inputs plus local deviations.
* Stored correction leaves the original strand untouched. The extra
  row stores its fixed inputs and contributes t times its sign minus
  t times the template sign.
* Relative correction keeps the old strand intact and uses the
  same correction with inputs relative to the current template.
  All deviations start at zero.

All spare rows are terminal. The linked information is an earlier
row index, the incoming values or deviations, and the seven entries
of t. The corrections require an extra subtraction in scoring.
Existing rows cannot read the spare. Deletion drops the entire
extension, including its reference. Do not orient an edge according
to a desired decision, a resource outcome or a forecast.

## Synthetic mating challenge

The archived [inputs](inputs.json) contain expressed sums only.
There is no claim of recovering actual parents. Sort each source
and endpoint census by increasing width then code, repeating each
entry by its multiplicity. For each of 209 earlier and 10 later
populations draw 128 focal individuals uniformly with replacement
among widths 1 to 5. Take a uniformly random earlier unit and a
uniform partner in the same population whose observed width is
at most the focal width. Self matches and empty partners are allowed.
The restriction avoids collisions at the new location. Report their
frequencies. Select the same individuals and template across all tests.

Use the 32-bit generator xorshift32 (13 left, 17 right, 5 left)
initialized by the population key XOR 0x13572468 at entry or
0x24681357 at the endpoint. Use unsigned high multiplication for
indices, in order focal, template, partner. It is a fixed diagnostic
sample, with negligible mapping imbalance, not an engine random stream.

For each paired graph consider two legal ways to allocate sums to
physical strands. For signed sum s the first allele is either
trunc(s/2) or the lowest compatible value max(−3,s−3). The second
gets the remainder. The latter is a deliberate stress case.
Both strands have the observed width. Unobserved loci stay zero.
For each allocation cross each focal strand with each partner strand
and average equally over the four combinations. Apply the structural
operation to the focal strand after the original expression and
before transmission. Check that the original paired controller
preserves the seven scores when the row is first added.

## Readouts

Use every six-balance history in {1,16,31} and repeat at
{100,500,900} with clipped states. Keep old input history fixed.
For the same cross without a spare as reference, count

1. any change of any pairwise score contrast with the spare intact,
2. any change after deleting it,
3. the fraction of one-step signed edits on the new sensory,
   incoming or motor positions that separates two histories with
   identical old signs. For this third endpoint count only a
   **new** split. Score zero when an unedited spare already splits
   an old class. Show any pre-existing split separately.

All comparisons pair identical synthetic crosses. Give each origin
equal weight, report the two allocations and two phases separately.
Check the full score calculation against the reduced difference
formula. Require equivalence of the two stored encodings before
deletion and independently of the two relative encodings before
deletion, for unedited spare rows. Include all zero cases. State
the effects of ambiguous allele assignments and the programming
and cost consequences of the relative rule. No tests on survival
or birth frequency. No ranking by environment success.
