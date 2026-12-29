# How long can a past balance directly change a vector4 choice?

28 December 2026. Registered before evaluating the diagnostic. This is
a host-side study of the [six-row update](../../cuda/genes.hpp) and
[scoring path](../../cuda/final/policy.cuh). No world runs, device
launches or founder assignments enter the test.

Hold the inherited controller, native weights, present observation and
identity fixed within each comparison. Vary only the supplied history of
post-payment energy balances. Test the following predictions.

1. With expressed width *w*, *w* common recent balances suffice to
   make every active hidden row, motor adjustment and winning action
   agree. Test both intact scoring and the challenge intervention that
   replaces the third balance with the second for scoring. Any discrepancy
   at or beyond this bound falsifies the implementation prediction.
2. Five common balances need not suffice at width six. Construct a chain
   computing latest minus sixth balance and use its sign to favor gathering
   or resting. Give the two copies 27 or 39 followed by five 32s. Predict
   gather versus rest. With one more 32, predict rest for both. Remove
   the final delay edge as a negative control and restore it as a rescue.
   Require unique winners throughout this witness.
3. At width three, use latest minus third balance with 27 or 39 followed
   by two 32s. Predict the same intact split and convergence to rest on
   third-to-second substitution, with intact choices restored when the
   intervention is lifted. The width-six witness should retain its split
   under the same substitution.

Compare the packed vector4 routines compiled for the host with the serial
native implementation. Check 512 prescribed pairs per width from zero to
six for each common suffix of one through six balances, using MT19937
seed 20261228. Include short and saturating values, the two halves of the
slot array and histories spanning a launch boundary. Keep counts of
different hidden states, changed seven-action adjustments and changed
winners separately. A gap below the bound need not change any particular
controller. Require exact agreement of the two implementations and repeat
in a separate build.

These are deliberately supplied policies and inputs. A winning contrast
would establish representability under the tested scoring rules. It cannot
establish evolution, feedback exposure, real-world reachability of a whole
history, the behavior of any sampled population, or individual learning.
The fixed observations exclude feedback through the environment and
changes in the agent's present physical state.
