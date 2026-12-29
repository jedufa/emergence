# An acquired prediction changed how many offspring a cell produced

29 December 2026 · [Roadmap](../../../../../../../../ROADMAP.md#start-here) · [D2](../../README.md) · [First protocol](PLAN.md) · [Viewer source](view/render.py)

[Follow-up on a single misleading meal](exceptions/README.md) ·
[Two episodes in the same life](exceptions/life.csv)

**Evolution produced a small rule for revising a prediction during
life.** Some simulated cells learned which food to gather and also
changed what they expected a pause to mean. The decisive test came
after a costly mistake. Keep everything else in the colony the same,
including the corrected food preference. Put just the old prediction
back into one copy of the cell. Over the next 128 ticks that copy
produced fewer offspring on average.

This is evidence of useful lifetime adaptation in an experimental
digital ecology. A simple four-state strategy explains the result.
The genome specifies the updating procedure. Each individual starts
with a new private state and a fresh food relationship. No acquired
knowledge is copied into its children. We did not observe a change
to the inherited connections during life or establish general learning
in an ordinary W32 population.

## Begin with a single life

In [pool 7000005](wild/README.md), at tick 53,690 one individual
gathered the wrong scent and lost ten energy. It changed both what
it preferred and whether it expected a pause to switch the paying
scent. Five ticks later it ate something the old prediction would
have led it to pass up. The correction was worth seven energy.

The environment changed again. This time the useful correction led
it to rest when the old prediction would have sent it to bad food,
saving nine energy. That was the same cell. It corrected both ways
twice during 316 observed ticks. The [full record](wild/replay.json)
was recovered from the original crowded population.

## Three different measurements

- **Can evolution find it?** In [fresh confirmation](confirmation/README.md)
  the exact rule appeared in 81 of 1,024 random endpoint draws with
  slow changes, 17 with fixed rules and none under fair resampling.
  Among unrestricted founders the corresponding counts were 21, nine
  and zero. Slow versus fixed missed its statistical threshold there.
  No exact table was supplied at birth.
- **Was the rule used in life?** Across the 1,024 slow populations
  with duplicated founders, [244 contained a cell](wild/README.md)
  that demonstrated both corrections on naturally occurring events.
  The 297,888 qualifying individuals include related descendants.
  Twelve of the 244 populations had lost all exact carriers by the end.
- **Did the information help reproduction?** The [paired forks](fork/README.md)
  chose the first eligible surviving correction in each pool, before
  future offspring or displacement were known. For the 265 eligible
  duplicated starts, keeping the correction yielded 11,742 births
  against 10,303. For the 80 unrestricted starts, the figures were
  3,829 and 3,374. These are gains of 14.0% and 13.5%, conditional
  on the opportunity. The advantage was small and inconclusive under
  fair future changes, and reversed when the rule always switched.
  An [independent replay](fork/audit/README.md) matched every paired
  future. These new continuations cannot tell us which particular
  original offspring depended on a correction.

## What evolved, what it costs and where it fails

The [ancestral history](lineage/README.md) includes two orders of
edits that reached the same mechanism. An apparent genetic reversion
increased measured utility while the early test stayed at four of
eight. The original sampled cell lived only two ticks. A grandparent
had time to show a correction. That motivated an all-life census.

The [first-mutation comparison](selection/README.md) replaces the
first exact newborn with a genetic copy of its parent in the same
population. The exact version averaged about 16% more immediate
offspring in 128 ticks under slow changes. This compares different
genomes. The separate [acquired-state intervention](fork/README.md)
compares the same genome. [A control involving children](selection/validation/README.md)
shows how their behavior can affect a parent's experience through
crowding.

The [price experiment](price/README.md) gives the extra bit a charge
of one eighth of baseline upkeep per tick and eight units per update.
Against the best free two-state rival, net energy was 577 versus 344
per life with slow changes, and 36 versus 310 with fair changes.
These are hypothetical prices applied to isolated copies.

In the [detached two-reversal test](trials/README.md), 482 of 1,024
slow duplicated starts qualified, though only 81 matched the entire
rule. [Independent checks](trials/AUDIT.md) prove that 202 beat a
two-observation accuracy ceiling by at least ten percentage points on
all four comparisons. None beat the strongest simple adaptive rival
on net energy. The [four-state W32 transfer](native/README.md) tested
one selected table inside four historical bodies. Each of 16 copies
on a schedule missed the first return after each surprise. All 48
following returns across the next three decisions were correct per
surprise and schedule. This establishes a mechanism on transferred
bodies, with four deaths per schedule. It does not show the native
architecture evolved that table.

## Two further evolutionary tests

1. **More memory and longer pauses.** [Noisy food](noise/README.md)
   defeated our forecasts for reproduction, held-out performance and
   the exact eight-state parity rule. [A designed update](caution/README.md)
   improved decisions but lost its energy edge at a modest price.
   With [variable interruptions](length/README.md), two pools
   independently evolved a six-state behavior effective across
   arbitrary pause lengths. The typical draw lost ground on new
   lengths. The [three-tick analysis](length/cycles/README.md)
   distinguishes prolonged waiting from a specific timing shortcut.
   [A fresh cohort](length/repeat/README.md) replicated the loss and
   yielded a third independent origin of the complete behavior.
   [Changing which pauses occurred](length/coverage/README.md) cut
   the pattern from 95 draws to one in 256 paired starts. Performance
   rose on unfamiliar pauses of six and nine ticks and fell on seven
   and eight. Mixing all four raised the share of scheduled correct
   returns by 3.96 percentage points.
   [Actual lineages](length/descent/README.md) trace how extra blanks
   first stopped triggering repeated changes.
2. **A different kind of experience.** In [three-scent colonies](middle/README.md)
   the middle cue is food. One solution uses a harmful meal to decide
   when to sample that cue again. Another uses a harmful meal at the
   high cue to infer when the middle pays. The study uses EIMF 1.1
   schedules in isolated evaluations. [Changing their layout](middle/jitter/README.md)
   shows how an advantage can depend on regularity in the task.
   [An exhaustive comparison](middle/bound/README.md) distinguishes
   capacity from how often evolution found a solution.

## How this relates to the wider project

The independent [D4 analysis](d4/README.md) found that altering
history often changed actions but rarely helped consistently across
settings. The [six new shared-GPU panels](../../../../../experience/erg_memory/d2/transmission/README.md)
isolated survival-time effects on a supported native population
model. No new controller was installed on the GPU. EIMF offered
separate test schedules. The new tables ran on CPU in this research
branch, with independent observers and predeclared comparisons.
No complete EIMF or Autopilot qualification is claimed for them.

The [archive](archive/README.md) and [state bounds](theory/README.md)
explain why we tested a small explicit table before expanding
capacity. The [replay note](noise/boundary/README.md) explains a
detected and corrected implementation error in an alternate build.
All affected preliminary continuations were excluded.

## Starting points for reproduction

Use Python 3.12 and g++ with C++17 from the repository root. Generation
commands require fresh output directories. Most measurements can
be reconstructed from the stored ledgers without rerunning evolution.
The [original census](results.json) has 512 assigned pools, each
under six conditions. With slow change, 64 active draws passed the
eight paired histories versus zero masked or unpredictable. There
were 455 occupied pools in both slow arms, with 8,019,108 more births
under active access. These totals count 89,259,192 displacements in
the active arm. More births do not by themselves imply more persistent
populations.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts
d=examples/research/duet/autopilot/lifetime/d2/colonies/shifts
python3 -BS -m "$m.census" | cmp - "$d/results.json"
python3 -BS -m "$m.generate" copies --jobs 4
python3 -BS -m "$m.generate" shadows --early --jobs 4
diff -qr copies shadows
diff -qr copies "$d/ledger"
python3 -BS -m "$m.view.render" Emergence_When_the_Rule_Changes.html
python3 -BS -m unittest discover -s "$d" -t .
```
