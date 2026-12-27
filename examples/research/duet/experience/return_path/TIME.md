# Did the return fail because the change came too quickly?

This is a follow-up to a **failed** [return criterion](PLAN.md) on seed
4011361055. Under the original ABA schedule the own preference at
72,000 was 22,359 / 24,432, at 144,000 it was −19,458 / 23,808, and
at 201,600 it was still negative. Extinction came at 206,471. We had
observed the outcome before proposing this extension. No new origins
are claimed. Keep that failure regardless of the following outcomes.

## One longer history

Replay the identical near world through 144,000. Continue under the
original A site schedules at mild risk until tick 316,800, three times
the original mild duration for this return. The first 201,600 ticks
must match the earlier ABA history exactly. At 316,800 change to risk
384 per 1,024 for the final 14,400 ticks. Check the intact trajectory
through 331,200. Use the same signed criterion as before in the final
two hard windows. Keep all losses. No further length choice on this seed.

## Paired futures at several waiting times

Make 16 paired alternatives to the final return. At 144,000, change
only the site-risk seed to 3821000039 + 9973*i for i from 0 to 15.
Use alternating risk 144 and continue for up to 172,800 ticks. At each
wait of 0, 57,600, 115,200 and 172,800 fork a full copy for a challenge
of 14,400 at 384, leaving the original mild trajectory untouched.
Each alternative uses its own new high-risk key 3831000051 + 99991*i,
shared across all four waits and distinct from its mild key. Index the
new challenge weather by *local* challenge time so all four waits get
precisely the same exogenous site sequence. All other clocks and RNG
counters continue absolutely. Within each fork keep the agents, working
state, mutation, fields and descent intact. At the longest wait add a
copy with only two readings (repetition), and another replacing just
the third with the second.

Report living sources, responses, survival at each wait and all ties.
Do not count maps as independent evolutionary origins. These comparisons
are descriptive for the selected source. Extra time includes changes to
the ecological fields, population, genome and available mutations.
Earlier waiting times cannot be retroactively chosen as new endpoints.
No live CUDA, platform default, or previous experiment changes.
