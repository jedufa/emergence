# Does the six-unit ceiling matter?

This follow-up was proposed after inspecting partial [growth](../growth/PLAN.md)
results. The alternating hazard task showed a clear need to test multiple
balances and allowed a particularly clear [decision trace](../lineage/README.md).
The hazard series run on even and odd ticks and last eight samples each,
so they could reward using more than six observations. Useful responses
might also require just a few. The observed performance of the original
arm may have influenced this choice. This comparison is exploratory.

## Fixed follow-up

Re-use **all 64 alternating origins**, with the exact prepared founders,
one blank unit per copy, index ordering, structural mutation, point
mutation and 57,600 + 14,400 tick schedule. Increase the selectable
ceiling from six to twelve. A width of twelve buys 252 physical loci per
copy, compared with 90 at six. Wider copies experience more mutations at
fixed per-locus rates. Do not change initial size, probabilities or the
numerical safeguards. The old development key 1050000013 is only for a
smoke check. No replacements, tuning or stopping on partial results.
Repeat technical failures with identical inputs.

Keep an intact simulation from founding. From the same pre-shock state
also challenge three copies with reduced history at scoring only.

* **Short** keeps two balances and pads by repeating the older one.
* **Repeat** keeps six and repeats the oldest of them.
* **Zero** restarts computation from a zero state before those six.

Compare intact survival to the [six-unit intact ceiling](../growth/PLAN.md)
from the earlier panel and to each of the three challenge branches.
Use two-sided exact sign tests on discordant origins with Bonferroni
adjustment over four tests. Require adjusted p below 0.05 and a favorable
direction for each stated improvement. To infer a benefit of access
beyond six, require wins over **both** six-reading controls. A structural
ceiling effect and a scoring history effect are separate questions.
A null result cannot establish equivalence.

## Decision checks

At each boundary, reconstruct the next decision on scratch storage under
full, repeat-six and zero-six access. Include site diffusion and the
native field update. Record width above six, depth above six, both silent
pairs, and eligibility (width and available age both above six). Count
score-vector changes under repeat, action changes under each restriction,
and individuals whose actions change under both. The new actions can
differ from each other. On restricted paths the full choice is itself
hypothetical. Use intact and source measurements to describe use. These
counts measure sensitivity, without attributing benefit or claiming
that any particular lag is necessary. A zero count at a boundary does
not rule out changes at intermediate ticks.

```bash
c=examples/research/duet/experience/ceiling
python3 "$c/study.py" ceiling.csv --jobs 4
python3 "$c/study.py" ceiling.csv --check --against fresh.csv > effects.csv
python3 "$c/study.py" single.csv --one 0
```

The growth study supplies fresh.csv. Each ceiling row uses the same
growth output fields after eight new census counts. A solo run keeps
only the intact path.
