# When can a cell tell what a gap predicts?

[Population question](../PLAN.md) · [Decision certificates](results.json) ·
[Changing rules and noise](RATES.md) · [Roadmap D2](../../../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime)

**Two meals can identify the rule if an odd number of gaps separates
them.** One meal identifies the current paying scent. With an even
number of gaps the second observation is the same in both worlds.
Count separate interruptions, regardless of how many blank ticks each
one lasts. A rest tells the cell nothing about the food it left behind.

These are mathematical controls for a small digital ecology.
No reference table enters a population. We first remove unrelated
changes, birth, death and energy limits to isolate the information
problem. The [rates](RATES.md) then allow a personal rule to change.

## A rule that works

A cell keeps a preferred sign and a guess of whether the world
reverses food at gaps. It gathers on its preferred sign and rests
otherwise. The only outcome input is whether energy rose. After
a harmful gather, change both the preference and the guess. On a
blank, change preference only if the guess says to reverse. If a
gap can last several ticks, count it only on the first blank.

This is possible with **four internal states** for one blank per gap,
or **six** for arbitrary positive lengths. The first guess is arbitrary.
The first meal always fixes the preference. A wrong initial sign can
produce a harmful meal before the cell has any evidence about gaps.

At the next meal, the sign predicted by a wrong guess disagrees
with the actual sign exactly when an odd number of gaps intervened.
The harmful meal then corrects both. A correct guess stays correct.
There can be at most two harmful gathers in a fixed, noise-free life.
There can still be arbitrarily many missed opportunities. A cell
that keeps seeing the other sign can rest indefinitely. With fair
independent cues each signed offer has a one-half chance of sampling.
Nothing guarantees the cell lives to see an informative comparison.

For example, the cell eats good negative food, encounters a gap,
rests on positive food, encounters another gap, then eats good
negative food. The observations are identical under both rules.
That middle rest was correct in the stable world and wrong in the
reversing world. [Executable counterexamples](proof.py) also show how
two consecutive blanks defeat a cell that counts every blank.

## What is minimal?

Assume a deterministic controller with no clock, other memory, energy
readout or signal of changes. It chooses one of two signed cues to
gather in every state and rests on blanks. A gap follows a signed
offer and another gap requires a further signed offer. The goal is to
prefer the correct sign whenever it is identifiable from voluntary
meals. With independent fair birth sign and rule, ties leave both
choices equally accurate for that decision. This criterion does not
maximize lifetime energy.

* Present the cell's preferred cue twice, separated by one gap.
  Both are meals. The initial sign and rule can produce all four
  combinations of final sign and inferred rule. These cue sequences
  are possible for any controller in this class. Opposite signs must
  give opposite actions. Two equal signs with different rules must
  give opposite actions after one further gap. This forces four states.
* For arbitrary lengths, the two reversing contexts immediately
  after the first blank require two more states. Another blank would
  continue that gap. It would start a new one from a signed context.
  To separate a pending reversal from a stable context of the same
  sign, present one signed offer, a blank and another signed offer.
  Any meal before the distinction produces identical feedback.

[The verifier](proof.py) enumerates all reachable combinations of
controller state, feasible hidden worlds, preceding symbol type and
harmful-meal count. It closes the graph with 19 nodes for each model.
All six or fifteen pairs of required contexts have separating
continuations. In the saved histories, A and B are gains, a and b
are harmful meals on negative and positive scents, minus and plus are
signed rests and a dot is a blank. In the separating cue strings a
and b simply specify which sign to present.

## How many four-state genomes qualify?

A **clean** controller is correct whenever the sign is knowable in
the fixed, noise-free model. A **full** controller also matches
the switching rule on every possible signed feedback history,
allowing either starting sign and starting guess. All full controllers
are clean. The converse fails.

Four states leave exactly one state per settled sign and rule.
A gain or a signed rest in a settled context must retain it. On a
blank the sign changes only in the two reversing states. This
destination is forced even though the next cue must be signed.
If the rule label were wrong but the sign correct, a signed rest
would preserve the wrong label and expose it at the next gap.

There remain four destinations after harmful meals. With a stable
initial guess, losses at the initial preferred sign must switch to
the other sign and the opposite rule in both modes. One such loss
can diagnose reversal after an initial win. An initial loss can
instead move the cell into the reversing guess, where an odd gap
and another loss diagnose stability. The two losses at the other
sign cannot occur from birth under the clean law. Their destinations
are free. With a reversing initial guess either sign can be preferred
before the first meal. All four loss transitions are then forced.

[Exact enumeration](exact.py) tests all 24 labelings and 256
assignments of the four loss destinations. An independent observer
checks the clean criterion. A second graph compares against the
switching rule on arbitrary outcomes. Eight impossible gains while
resting or on a blank multiply every passing count by 4⁸.

| Class | Reduced tables | Legal 60-bit codes |
|---|---:|---:|
| Clean, including full | 204 | 13,369,344 |
| Full, any initial guess | 24 | 1,572,864 |
| Full, initially negative and stable | 6 | 393,216 |

The denominator is 6⁴ × 4²⁴ = 364,791,569,817,010,176 legal codes.
These counts give no frequency estimate under evolution. Duplicated
two-state founders cannot visit four states. Classify only active
four-state codes. The masked controller cannot qualify.

## Reproduce

From the repository root with Python 3.10 or later, the first
command checks both saved result files. The others print the two
calculations. No simulator, GPU or third-party dependency is needed.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.theory
python3 -BS -m unittest "$m.test_theory"
python3 -BS -m "$m.report"
python3 -BS -m "$m.edges"
```
