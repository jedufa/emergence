# A fixed local rule with a wider view

Exploratory extension of the [independent repeat](REPEAT_PLAN.md).
The 24-origin pilot ended with no final survivors. Across those 24
origins the stationary two-neighbor rule still admitted 135,022
gathering parents under personal payment and 188,387 under shared
payment after 2,400. These are counts of parent roles. The repeat
is running. I have seen progress counts and times but no outcome
rows from it. Neither the wider rule nor its outcomes has been run.

Test whether a neighborhood larger than the four adjacent cells can
admit gatherers early and sharply restrict them later **without any
calendar change in mate eligibility**. A gathering parent is eligible
if at most **8 of its 24 other sites** within Chebyshev distance two
are occupied. Use the toroidal 5 × 5 square without its center after
movement and deaths, before mate choice. Each potential parent is
evaluated separately. Actual mates still have to be cardinal neighbors.
Resting parents always pass this action check. The threshold lies
between six and twelve, the neighborhood counts expected under a
simple independent-site approximation at initial and maximum density.
Neither occupancy independence nor uniform mixing is assumed in the
simulation.

Apply this single rule (W) to the same 48 seeds and both payment
schemes as the repeat. Reuse its L and T comparators. Keep all other
settings, challenge copies, early establishment endpoint, final
survival endpoint and accounting from [the pilot](PLAN.md).
Predeclare eight separate paired comparisons, W versus L and W
versus T within each payment scheme at both endpoints. Use all 48
origins, two-sided exact sign tests dropping ties, multiply by eight
and require a positive contrast and adjusted p below 0.05 for an
advantage. The comparison reuses controls. There is no independent
confirmation panel for W.

Separately, report the proportion of potential gathering pairs allowed
in steps 1–2,400 and in 2,401–57,600, and the fraction of births
involving gathering parents in each period. Show denominators. Also
restrict both periods to the same worlds alive at 57,600 to describe
the change in persistent populations. Conditioning on survival can
change the result. Zero opportunities make a proportion undefined.
A reduction in any of these measures is not itself proof of a survival
advantage or of permanent closure.

On exactly the W states, also score each potential pair against the
old four-neighbor rule L before choice. Record passes under both,
only W, only L and neither, for each reporting interval. This asks
whether the wider rule itself changes eligibility in these states,
without assuming the same pairs or choices in an actual L history.
Compare early and mature windows (1–2,400 versus 55,201–57,600)
within each W entrant, including ties and any increases. Report how
many entrants still had gathering parents in the final mild window.
No counterfactual eligibility affects a decision.

Record every failure and all live-window observations. Cross-check
the radius count against a second implementation for all gathering
parents at birth. Compare the full alternative mate-choice build on
the first seed in both arms. Never change the native production files
or run on an accelerator.
