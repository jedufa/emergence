# Which founders can sustain a line of descent?

The bare serial W32 initializer supplies an action bias of 100 at one
intercept per copy, while other policy alleles are drawn from −2 through 2.
The research initializer supplies a forager. These are different starting
points. Do they differ before the population has time to discover memory?

Use [the growth study](../growth/PLAN.md) and its unchanged mild blocks
condition, growth rule and strict two-parent fee. This is a comparison of
**starting rows under the new study rules**. Even an exact bare row does
not restore the unmodified transition function, old archived experiments,
or another historical controller. The bare native engine cannot generate
these variable chromosomes on its own.

## Procedure fixed before fresh seeds

Use 64 seeds in the order 2001000017 + 2113 × i for i from 0 to 63.
One earlier test at 1050000013 showed that a bare start can have children
and still end without any grandchildren. It motivated checking all 12
combinations for 2,400 ticks. Take one measurement window, retain every
failure and use identical inputs for technical retries.

* **Policy.** Bare leaves the strong action intercepts in place. Unforced
  takes the exact underlying −2 through 2 draws at those loci, preserving
  every other initial policy weight. Forager installs the study's energy
  response, including the cutoff of 64.
* **Reserves.** Use either the original 160–191 with two agents at 300, or
  30 for every founder, matching every newborn.
* **Layout and traits.** Either keep the original layout and traits or
  scatter the founders and zero the non-sex traits as the study does.
  This last change bundles two factors. It cannot isolate placement.

In the bare policy, original reserves and original layout condition,
require a byte-for-byte match between the starting state row and a
separate direct call of the native initializer. For this condition and
its unforced-policy counterpart, continue the very same world through
57,600 ticks and the 14,400-tick risk increase. Record empty windows after
extinction. All other combinations stop at 2,400. These are CPU experiments
with an extra sensor and blank mutable unit. No one supplies trained genes.

## Readout

Use first-window indicators for at least one child becoming a parent
and for at least one survivor. For each of the four reserve/layout
settings, contrast unforced minus bare and forager minus unforced on
each indicator. Use one family of 16 contrasts on matched seeds and
20,000 common origin resamples with NumPy seed 20010091. Report two-sided
95% percentile limits and bounds at tails 0.025/16. Interpret strictly
positive lower family bounds as support for the tested direction.
Constant samples and small counts do not estimate population certainty.

Descriptive measures include birth counts, first birth with at least one
nonfounder parent, first child at width two or larger, first child with
structural depth at least two, maximum ancestral distance and long
survival. A child's distance is one plus the larger parental distance.
First times count completed ticks starting at one. Zero means no event.
A wide chromosome or a path is insufficient evidence of decision use.

```bash
p=examples/research/duet/experience/launch
python3 "$p/study.py" launch.csv > launch-effects.csv
python3 "$p/study.py" launch.csv --check > checked-effects.csv
```
