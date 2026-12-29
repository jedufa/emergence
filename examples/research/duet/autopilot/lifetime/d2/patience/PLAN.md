# Does an extra history bit change the price of probing?

29 December 2026 · [Revisit experiment](../revisit/PLAN.md)

The local four-state controller acquired a fixed retry interval.
Here supply a choice of intervals so that the number of hidden
states no longer limits the longest possible wait. Test whether
history has value beyond the last feedback and a clock. This is
a separate finite instrument, with a designed way to decline offers.
All energy costs and all false starts count. This ledger omits
mortality and charges nothing extra for different storage sizes.

## One symbol per independent lifetime

Observe 96 presentations of one symbol. Charging and intake are as
in the [ledger](../bit/PLAN.md). A rest costs one unit and reveals
nothing. Gathering earns four net on good and loses eight net on bad.
For each lifetime the agent starts with private bit zero. Its
encoded initial wait may include never gathering. After each gather
the only new observation is whether net energy increased. At cell
i = 2 × current bit + gain, choose a new bit and a wait. Refuse
exactly that many subsequent offers, then gather again if alive
in the administrative window. No feedback from rests enters the
table. Wait choices are 0 through 8, 12, 16, or permanent refusal.
There is no countdown signal supplied by the environment.

Enumerate all 12 × 24^4 rules. Use the same opportunity set to
compare a rule without the extra bit (identical cell outputs across
states with next state fixed to zero), an update in which the new
bit sees only the latest gain, and an unrestricted rule. Rank on
total training energy only. Resolve ties by the smallest code,
with the initial wait index least significant, then the four cells
in increasing order. Cell digit equals wait index plus 12 times
the next bit. Keep all tie counts. Record costs and re-evaluate
the selected rules independently.

Draw 16 change schedules per regime and pair each with both initial
values. In stationary there is no change. Slow repeatedly reverses
after 12 through 19 visits chosen independently. Fast repeatedly
reverses after 3 through 7 visits. Pool all three equally for
training. Choose no controller on test data.

## Blind evaluation and controls

After freezing, use 256 new pairs in each of the three regimes.
Add four transfer tests. In the first, independently switch with
probability 0.1 before each subsequent presentation. In the next
two tests change from stationary to a slow process after 48 visits,
or vice versa. Preserve the current value at the boundary, starting
a fresh interval as necessary. In the fourth, draw independent
fair outcomes at every presentation. Nothing signals a change.
Use independent draws by regime and pair opposite start values
with the same subsequent flips. Do not select or shorten tapes.

Compare the frozen unrestricted rule with both restricted optima,
an always-rest policy, the earlier retry-three policy, and a
version of the unrestricted rule with acquired state cleared
after every gather. The clearing leaves the just-chosen delay
intact. Include a sham copy. Count actions, bad probes, missed
gains, total net, paired wins, responses to equal feedback under
different prior bit values, and outcomes after the midpoint.
Report how much any extra state can cost per presentation before
the return difference vanishes.

Predict history earns positive incremental net across the three
equally weighted fresh regimes relative to the optimized no-bit
rule. Require that a prior-bit difference changes the chosen
delay on at least one experienced common feedback value. Compare
against the one-step update, even if it matches full. A stationary
context can make every repeated probe a waste. Any benefit in
these supplied clocks and tables is separate from evolutionary
accessibility, transfer to physical bodies or learned intent.
