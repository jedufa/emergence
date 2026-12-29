# The last case agrees for every strictly positive input history

29 December 2026 · [Registered reduction](REDUCED_RESULTS.md) · [Exploratory check](terminal.py) · [Receipt](terminal.json)

The registered search left one event unresolved. This separate check
was designed **after** that result. The returning controller and its
only earlier candidate have different hidden values, yet from a cold
start their private motor score differences agree for every sequence
of strictly positive readings, of any length.

## Why the scores agree

After removing irrelevant rows, both controllers have five rows.
Their first four equations agree. Those rows receive nothing from
the fifth and therefore remain identical after every update. Let
`C` clip to the integers from −1,023 to +1,023 and let `E` be the
new reading. The first row updates to `C(E)`. Its old value `x` is
zero initially and nonnegative thereafter.

| Fifth row | Update | Sign for E > 0 |
|---|---|---:|
| Returning pair | C(−E) | −1 |
| Earlier candidate | C(−E − x) | −1 |

The fifth row has no self-link and no path into another state update.
Its only effect is its sign times the same six relative motor weights.
Clipping preserves the negative sign. This proves equality at each
decision for positive histories, including histories far longer than
the tested panel.

Allowing zero breaks the proof. After readings **1, 0**, the last
values become 0 and −1. Two readers verified a returning-minus-earlier
difference of (384, −96, 192, 384, 192, 192) in motor scores relative
to rest. This control deliberately goes outside the positive domain.

## Checks and scope

None of the 3,840 signed permutations of the five rows matched the
equations and relative votes. Grouping rows with equal or opposite
updates left four groups in the returning controller and five in the
earlier one. The grouping starts with all states zero. Each pass
combines coefficients for the current groups, accounting for sign,
then groups equations equal up to sign. At a stable grouping the
signed relations hold by induction because clipping is odd. The
unequal group counts did not provide the certificate. The sign of
the last row did.

Of the [42 returns through different pairings](RICHER_RESULTS.md),
33 had identical expressed equations and six more agreed after
reduction. This last result raises the count to **40 of 42 for all
strictly positive input histories**. Two returns have distinguishing
positive inputs. These are repeated events in one population. Equal
private scores alone establish neither the same action nor a benefit
to the individual.

## Reproduce

From the repository root, reuse the [two external archives](../README.md#reproduce).
The exploratory command checks which case remained open and tests the
algebraic conditions on that case.

```sh
m=examples.research.duet.autopilot.lifetime.retention.parentage.assembly.access.window.population
python3 -BS -m unittest "$m.test_terminal"
python3 -BS -m "$m.terminal" --work "$work" --observations "$observations"
```
