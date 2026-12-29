# Does the advantage come from one life or from later generations?

Follow-up after seeing the two sets of 8,192 paired futures for
each resident. The first resident had a clear change in the sign
of the survival advantage. The second showed a benefit when
pauses were safe and a near tie when they were risky. All prior
experiments changed the resident table and what offspring could
inherit together. This test separates them by intervention.

Keep all assignments, starting states and random streams. Cross the
resident's functional destination with the destination passed on to
its immediate offspring. Set the inherited version **before** the
usual random mutation attempt. Descendants then transmit their
actual tables, including mutations, normally. A child always starts in
state zero. No acquired state is copied. Other cells remain untouched.
Because only a resident's own births can distinguish the two inheritance
settings at fixed resident policy, require exact equality of every
summary counter for pairs where that resident family never produced
any births. Use the same previously measured diagonal arms, and verify
the diagonal on a small replay with the new implementation.

Write the mean outcome in the four cases as RR, RC, CR and CC,
with the first letter describing the resident (retain or clear), the
second transmission. Use the within-future contrasts

* Resident effect = ((RR − CR) + (RC − CC)) / 2
* Transmission effect = ((RR − RC) + (CR − CC)) / 2

Their sum must recover RR − CC for every future. This split allocates
any interaction equally. Also show both simple effects and the
interaction. Estimate errors from future-level contrasts. Compare
effects on family presence at 1,791 ticks, terminal size and births.
Predict that the favorable timing contrast (Between minus After)
is larger via transmission for **both** residents. A failure in either
rejects this directional prediction. Report discordances even if the
total contrast is small. This is a counterfactual study within selected
populations. It is not a new inheritance mechanism in the simulator.

## Results

[All paired estimates](crossed/effects.json) · [Ordinary comparison](FAMILIES.md)

The transmission component was larger in both residents and in
each half. For 12000095 the benefit of retention changed by 5.35
percentage points between environments. Its decomposition gave
1.26 points to the resident's expression and 4.09 to what it passed
on. For 12100096 the corresponding change was 2.42 points, split
into 0.25 and 2.17. These terms are averages over the two
settings of the other factor. Rounding can affect the sum.

The excess of transmission over resident effects was 2.83 points
(approximate paired 95% interval 1.36 to 4.30) for 12000095 and
1.92 (0.87 to 2.97) for 12100096. All 16,526 no-birth comparisons
were identical. Where the intervention changes the inherited version,
the table changes before the ordinary mutation proposal. The edit
counter measures additional mutations only. In the crossed CSV files
reset describes the resident's behavior. Its offspring receive the
opposite destination before mutation.

This is inheritance of a response rule. A newborn starts in row zero,
without its parent's meals or acquired state. The survival effect of
a rule passed on repeatedly can exceed the contribution of one life.
