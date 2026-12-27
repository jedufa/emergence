# Closing mating eligibility in stages

Prospective CPU pilot, 27 December 2026. Starting point is the
[opening study](../README.md), especially [stationary eligibility](../LOCAL_RESULTS.md)
and [abrupt closure](../CLOSURE_RESULTS.md). The previous populations
do not contribute to any new denominator.

Use 24 matched seeds 4271000011 + 13007 × i, i = 0 through 23. Keep all
extinctions. Cross four rules with two ways of paying. Retain the
[independent random policies and ecology](../LONG_PLAN.md) with 256
founders, empty added strands, 30 initial energy, masked direct clock,
ordinary mutation, 60 required for mating, 15 paid per parent and 30
assigned to the child. No intervention on inheritance or action scores
in the intact histories.

At mate choice, after movement and deaths, let K limit the number of
occupied cardinal neighbor sites of **each gathering parent**. Resting
parents always pass the action test. Actual actions and costs stand.

| Code | Steps 1–600 | 601–1200 | 1201–1800 | 1801–2400 | Thereafter |
|---|---:|---:|---:|---:|---:|
| R, rest only | 0 | 0 | 0 | 0 | 0 |
| L, local | 2 | 2 | 2 | 2 | 2 |
| A, abrupt | 4 | 4 | 4 | 4 | 0 |
| T, taper | 4 | 3 | 2 | 1 | 0 |

K=0 excludes all gathering parents because the partner occupies a site.
The taper reduces eligibility sooner at the same closing date. It does
not match the number of mating opportunities. Only R and L have no
clock in mate choice. P charges each agent personally with probability
expressed width / 128 each step. S redistributes the same assessed bill
without replacement through 57,600. Thereafter everyone pays personally.
Risk rises from 144 to 384 per 1024 then. Run to extinction or 72,000.
Keep separate challenge copies with only two readings and with the third
replaced by the second as in the earlier study. Neither feeds back.

Primary contrasts are T versus A and T versus L, within each payment
condition. Record wins, losses and ties across **all** starts for
survival to 72,000 and establishment of ordinary reproduction (alive
at 4,800 with a rest/rest birth during 2,401–4,800). Use exact two-sided
sign tests dropping ties, multiply by eight, require adjusted p below
0.05 and a positive difference for an advantage at that endpoint. This
small pilot can readily miss differences in rare final survival.
Describe payment differences, complete rest-only controls, counts
entering risk, late births by parental action, decisions, payments,
deep paths and restricted outcomes. A rest/rest birth under L does
not establish independence from simultaneous gathering eligibility.

Check equal A/T prefixes through 512, absence of any gathering parents
after closure for A and T, all accounting and all restrictions. Compare
a second occupancy and mate-choice implementation on index 0 across
all eight arms. Compare R and A on that index against the original
clock-only implementation. Keep the compact per-origin data, hashes
of window records, code and any failed checks. Repeat identical inputs
after repairs. No production or GPU changes.
