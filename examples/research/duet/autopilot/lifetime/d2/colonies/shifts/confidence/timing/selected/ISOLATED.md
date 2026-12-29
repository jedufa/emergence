# Does an individual benefit in isolation?

This calculation follows the family result, where the placement edit
hurt in both ecologies while the older-outcome edit showed no clear
benefit in the original environment. It also follows the comparator
study, where a simple four-state rule did well. Freeze this before
opening the new probability calculation.

Use the actual table, the two single edits, the double and the two
winning strength-two policies. All reachable rows must gather one
signed food exclusively and refuse every blank. The simple policy
has two strengths per food. A gain selects the stronger state. A
loss there drops to weak, and a loss in weak switches food. The
reset variant also drops to weak when a blank occurs. Under fair
initial signs and offers the starting food is symmetric.

Use the independently tested finite-life calculation, including
mortality and lethal costs. Run 192 signed offers or death. No
births or mutation. Allocate a fraction f of the 1/32 scheduled
switch rate to offers following any pause. Test 0 to 1 in steps of
0.05, including the two selection environments and the old flat
exposure at 0.20. Predict greater survival of the unedited table
than the placement edit at f=1, with reversal at f=0 if this same
transition tracks staleness in isolation. Record the sign of the
other edit and the strongest simple policy without prespecifying
a direction. Do not equate this with family survival in competition.

## Results

[All 126 outcomes](isolated.csv). We summed probability over hidden
food sign, private row and energy until death or the 192nd offer.
The expected net includes the lethal loss. Run `node isolated.js` in
this directory. The calculation asserts conservation of mass and
energy and the symmetry of the two food labels for simple policies.

| Policy | Between survival | Between net | After survival | After net |
|---|---:|---:|---:|---:|
| Original | 85.62% | 165.33 | 87.61% | 188.11 |
| Placement edit | 72.78% | 119.80 | 72.30% | 119.72 |
| Order edit | 85.15% | 162.91 | 87.32% | 186.90 |
| Both | 69.59% | 108.74 | 69.16% | 108.71 |
| Two strengths | 91.89% | 217.38 | 90.78% | 215.51 |
| Two strengths with reset | 90.52% | 199.24 | 93.25% | 241.14 |

The placement edit again hurt in both environments. The predicted
reversal failed. The order edit had a small negative individual
effect in both. The family sample could not resolve a benefit of
that size. Each simple policy beat this example on both metrics in
both environments. The better simple rule kept its extra strength
over a safe pause and cleared it when the pause carried switch risk.
