# What kept two old signals alive?

28 December 2026. **Post hoc** investigation of the two longest
replacement forks in [first.json](first.json). Their edits (−8 in both
cases), intervening identical choices and eventual winners are known.
Other doses and neighboring edits remain to be inspected. One historical
CPU world, with diagonal links. No GPU or new evolutionary claims.

## Predictions

Use UID 216255 after choice 138 and UID 216457 after choice 3.
They share a private update through row four. Let E be a balance and
let L denote a delay of one step. With no clipping the first three
rows receive E, (1−L)E and (1−L)²E. Row four receives

    h(t) = −E(t) − E(t−1) + E(t−2) − E(t−3) − h(t−1).

After an impulse of size d, predict fourth-row differences of −d, 0,
d, −2d, +2d, −2d and so on. In the five-row individual, row five
receives the previous fourth row minus current E. Verify the exact
coefficients and check clipping on both paths up to the first changed
choice. Compare all private states against the scalar recurrence.
A different sign need not change the winner. Count the first changed
score vector, first changed action, and final vote margins.

* Test all nonzero integer perturbations from −16 to +16, provided the
  balance stays positive. For each original edit and target, count how
  often an earlier winner changes, how often the first change is at
  the target, and how often no winner changes by the target. Report
  the full dose set and the strictness of the winning margins.
* For every earlier point with at least six further common updates
  before that decision, insert the same −8 impulse if legal. Keep
  denominators and separate the two parities. These are imposed
  readings. Even a value matching an actual bill would not by itself
  make the altered observation a physically realizable trajectory.
* Test a one-point nuisance shift of any one ordinary action score in
  either direction at the target, holding it identical between paths.
  Repeat with eight points. Preserve deterministic tie-breaking.
  Distinguish storing the impulse from crossing a motor boundary.
* Clamp only row four's diagonal contribution to its factual value on
  the next update after the original impulse and separately after four
  common updates. Predict the latter erases the persistent effect.
  Also restore the altered value after the latter intervention on
  a separate copy. Test convergence, the terminal scores and the
  intervening winners. The earlier intervention need not remove a
  difference still moving through the other rows.

Retain both cases regardless of outcome, and report any failure of the
model. No inference about benefit, acquired rules or independent origins.
