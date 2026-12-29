# A secondary lower bound when two individual effects are missing

Post hoc, 28 December 2026. The [direct duration study](DURATION.md)
uses logical arm totals only. Its unresolved comparisons stay unresolved.
This additional calculation uses a **separate physical-work inequality**
from the complete cross_blank measurement. No held-job counters enter
the analysis. The algebra and lower bound were derived before this note.
It is an exploratory observation, not an earlier prediction.

Use B and F for ordinary blank and fresh, X for exchange, L for scoring
substitution and W and R for withdrawal of all marked inputs or just
row three under fresh signs. The completed logical sums identify B,
P = LB + XB, J = XB + F, and A = F + LF + W + R. Therefore

    2(B − LB) + (F − LF) = 2B − 2P + 2J − A + W + R.

The factor of two cancels the otherwise unidentified exchange term.
This is a weighted contrast. It cannot establish the sign for either
growth mode by itself.

The [cross_blank](../plans/cross_blank.json) arms are XB, XF, F and
ordinary copy. The only possible duplicate development per assigned
origin is for fresh growth. [The schedule](../../cuda/sprint/prefix.cuh)
groups by development key, mode and prefix. [The stream runner](../../cuda/stream/runner.cu)
advances each challenge separately. All 8,192 development keys are
distinct. Thus physical savings in this panel cannot exceed one
complete fresh development per origin, summed across the cohort.
A split batch can decrease the savings. We need an inequality only.

The reported savings of 111,727,910 ticks therefore lower-bound fresh
development. Both W and R include that work, plus at least one tick
per entrant and 14,399 additional ticks per final survivor. Their
sum is at least 226,569,682. The weighted contrast is at least
**1,826,234 ticks**. At least one of the two ordinary-minus-substitution
duration differences is at least 608,745 ticks. This includes all
entrants and cannot establish the direction for common failures alone.

Check that each illustration of nonidentification meets the same
necessary reuse inequalities across all ten completed 8,192-origin
panels. Do not equate physical savings with a measured treatment
effect or with the speed advantage of a device.
