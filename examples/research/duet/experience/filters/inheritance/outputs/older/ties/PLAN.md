# Does the fourth balance matter when the newest two are equal?

Prospective follow-up to the [older-reading test](../PLAN.md).
In its four fields the C→B baseline survived. Additionally replacing
D with E killed all four. We know those results and the
[terminal vote census](../../exceptions/README.md). The dominant A−B
term motivates splitting D→E by equality of the two newest balances.
This split has not been run.

Start each worker at tick zero with founder key 3869184017. Reproduce
the same frozen C→B continuation on field 3820034805 after 57,600.
Require its published 28 windows and exact 337-agent state at 72,000.
Keep real state updates, mutation freeze, personal costs, high risk,
births and C→B for all agents to 86,400 or extinction.

Keep the four [inspected fields](../data/outcomes.csv) as separate
checks. Add 12 fresh fields **3770000021 + 8303 × i**, i = 0 to 11,
changing only the food key at 72,000. For each field run four copies.

1. Continue C→B alone.
2. Also apply D→E whenever both exist.
3. Also apply D→E only when A equals B.
4. Also apply D→E only when A differs from B.

All tests use unaltered balances at that decision, including for
new descendants. Symbols A through F run from latest to sixth most
recent. Record when a replacement is possible, applied and changes
scores. On baseline decisions at zero-based tick modulo 19 equal to
seven, compare D→E against baseline using the same updated site and
action key. Count changed scores and choices separately on ties and
non-ties. Keep all failures and verify parentage and mutation counters.

## Expectations and limits

The forecast per field is survival for baseline and non-ties-only,
extinction for unconditional and ties-only. Record all exceptions and
the entire four-way table, separating the four earlier fields from
the twelve fresh ones. On the fresh fields only, test baseline versus
ties-only and non-ties-only versus ties-only for living endpoints.
Use two-sided exact sign tests of discordances, p = 1 without
discordances, multiplying each p by two and capping at one. Require
both adjusted p below 0.05 and both differences positive for a joint
survival claim. Other pairings are descriptive. These trials assess
food variation conditional on **one selected population**.

Require previous baseline and unconditional observations and terminal
digests on all four earlier fields. Repeat all four arms from zero on
the original field and first fresh field with alternate compilation
and the second history implementation. No production changes.
