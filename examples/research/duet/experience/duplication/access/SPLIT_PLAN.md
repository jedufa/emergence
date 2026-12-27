# Do spare rows expose distinctions the controller could not report?

[The first census](README.md) found new single-row patterns more often
after copy than blank. It found little advantage over randomizing signs.
A new pattern could be an arbitrary function of existing outputs.
This stronger test was designed after those results.

## Same population and fixed edits

Reuse all 82,645 eligible controllers and the same template, motor and
incoming-edit distributions, sign conventions and 729 balance sequences.
Include four conditions.

* Blank, exact copy and randomized signs on the same input positions
  as before.
* **Random positions** draws uniformly among all subsets of the n+1
  possible incoming positions of the same size as the template's
  support, then assigns independent fair signs. This controls for
  how many coefficients are supplied without preserving their locations.
  An empty support stays empty. No old rows are edited.

## Tests of information

For each signed edit ask whether there exist two grid histories with
identical sign vectors across **all** old units, including unused ones,
yet different signs on the new unit. A successful split is impossible
to implement from those current old signs alone, even with an arbitrary
function. The agents have additional native features, so this is a
claim about the memory outputs only.

Count three nested fractions

1. Any such split.
2. A split while also fixing the newest **two** balances exactly.
3. A split fixing every reading except the third, at a tie in the
   newest two balances.

Calculate uniformly weighted means per eligible graph, weighting by
agent count within origin and equally across origins. Report strict
wins, losses and ties for copy against each control. Show also whether
the first three arms give any split before an incoming edit, with
only the motor enabled. Repeat on the same histories using {20,21,22}
and {1,2,31} in place of {1,16,31}. These grids are robustness checks
on the same origins. They are not independent replications. Retain
zero rates and no-effect arms. Do not select among grids after testing.

This is exhaustive on each finite grid. No inference about realized
behavior or survival follows. Verify the established weaker endpoint
on the primary grid, verify nesting and cross-check a deterministic
sample of graph calculations by direct recurrence. Include concrete
witness histories, including cases where blank can do as well.
