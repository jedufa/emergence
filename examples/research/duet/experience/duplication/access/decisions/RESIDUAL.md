# An initially silent copy with two routes to a different action

In [the replay](README.md) a zero-output copy could change a choice
after a motor edit. A relative copy could do so after an input edit.
Can a single rule allow both while leaving the existing controller
intact through a change of partner?

Our [proposed operation](RESIDUAL_PLAN.md) gives the duplicate an
independent output allele m, initially zero. For each action let u
be the template's current motor sum, t = trunc(u/2), x the sign of
the template's hidden state and y that of the duplicate. Leave the
original contribution u x in place. Add

    t (y − x) + m y

The duplicate follows the current template's signed sensory and
incoming coefficients plus its own inherited deviations, initially
zero. Both states start at zero and use the same clipping. At every
step with zero deviations their values agree by induction. So the
extra term vanishes until a deviation or an output changes. Removing
a terminal duplicate drops the entire term. A newly paired template
can differ from its parent without breaking this argument.

## Direct checks

* At zero m, changing an input produces exactly the earlier relative
  effect. With equal states, changing m produces exactly the silent
  copy's output effect. Every score on all 4,680 [proposals](residual.csv)
  matched the corresponding earlier score. **432** choices changed,
  202 through inputs and 230 through outputs. The two counts were
  known before this check. They verify the construction. They are
  not independent evidence of better adaptation.
* We used all 108 physically phased strands from the selected 54
  observations, with repeated entries. There were 31 distinct strands.
  Of the 86 eligible entries, 24 were distinct. Across 5,748
  constructed pairings, nine real histories and every possible
  template, there were **253,224** checks. The new terminal and its
  deletion preserved the original scores in every check. A duplicate
  with fixed old inputs and debit changed contrasts in 31,092.
  These pairings are a stress test. Many are unrelated to actual
  matings. The fixed comparison uses the original signed inputs
  and half of the original motor sum before the partner changes.
* The [range check](residual.json) covered 819 combinations of
  template weights, signs and a single strand's output allele. Per
  action the combined signed contribution can reach ±9 from a
  previous ±6. Increased gain is a competing explanation in any
  future evolutionary comparison. A second ordinary row can also
  increase total gain.

A reference, a subtraction, a hidden state and a read of the current
template cost something. No experiment here has priced them. These
checks cover a new, terminal, single-strand addition with an existing
earlier template, no partner row at the new index, and no later row
reading the copy. They do not address conflicting references on two
strands, deletion of a template, multiple copies or their descendants.
The extra width may also change the energy bill. Score neutrality at
equal width says nothing about that bill. This operation remains a
private assay. The [natural growth study](../../PLAN.md) uses ordinary
silent wiring, without this correction.

Run `python3 -BS residual.py` from this directory. The calculation uses
the [same 27 native score pairs](native.csv), with no choice filtering.
