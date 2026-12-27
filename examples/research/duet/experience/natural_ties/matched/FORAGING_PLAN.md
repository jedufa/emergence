# Does an agent take another meal after a pause?

We have seen many C→B probes change a gather to a rest on A=B in
[the decision study](../README.md). In the first six tested origins,
losing access to C only on those decisions also led to extinction.
Those observations motivate this additional measurement. The
[matched study](PLAN.md) has been specified, and none of its new
food fields has been run.

## Passive observation on the control trajectories

Use all 57 new matched-study control worlds, grouping three fields
per origin. Sample absolute ticks with remainder two on division by
five, starting at 72,002 so the last two observations both belong to
the new field. Count every living decision eligible for C→B by width
and age. Use ordinary scoring and compare privately against C→B at
the same updated site with the same controller and action key.
Check the original action and signed harvest against the step actually
taken. Nothing enters agent inputs or changes applied scores.

A, B and C denote the last three personal energy balances from newest
to oldest. Classify each eligible A=B decision as follows.

* A **gain and pause** requires a positive harvest and B>C two steps
  ago at the current site, followed by zero intake, no storage charge
  and no change in wealth at that same site last step. Under the
  accounting rules zero intake and unchanged wealth imply a rest
  without a parental transfer.
* A **loss and pause** requires a negative harvest and B<C instead.
* Keep all remaining ties together. Also report A≠B as a separate
  group, preserving failures and cases where the edited values were
  equal.

Within each group record the cases that changed actions, all
gather-to-rest and rest-to-gather changes and the actual positive,
negative and zero signed harvests. On gather-to-rest cases the
immediate energy advantage of the original choice over resting,
before reproductive transfers, is the actual signed harvest minus
one. Also compute a descriptive control with the same available
amount but the spoilage sign from the intervening step, the other
food stream. This is a private calculation, holding today's harvest
opportunity fixed. It is not a replay of another history.

## Two exploratory predictions fixed before the new fields

* More than half of all tied gather-to-rest changes will occur in
  the gain-and-pause group.
* The gain-and-pause gather-to-rest cases will have a larger total
  signed harvest with the genuine sign than with the intervening
  stream sign. Action costs cancel in this comparison.

For each, sum within origin across its three fields and test the sign
of the difference (gain-and-pause count versus all other tied
gather-to-rest changes for the first). Drop zero differences, use
two-sided exact sign tests, set p = 1 for no discordances and multiply
by two, capped at one. Require positive direction and adjusted p under
0.05 for each supported prediction. The test family is additional
to the matched intervention tests. Compare control frames and existing
dose records on both alternate-build origins with this observer off.

These measurements describe an evolved behavioral sequence. They do
not establish which circuit triggered a particular choice or whether
an agent predicts a future outcome. Food is generated in two interleaved
streams and repeated visits to a given stream can be correlated.
Selection and the choice to remain on a site can influence the sample.
