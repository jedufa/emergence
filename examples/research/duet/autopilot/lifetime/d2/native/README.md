# A0. Private state changed winners without reversing scent preferences

29 December 2026 · [Plan](PLAN.md) · [Counts](results.json) ·
[Physical assay](../../living/METHODS.md) · [Roadmap D2](../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime)

In the larger historical archive, substituting only the other history's
private state changed a seven-action winner in **11 of 126 individuals**.
Substituting only its current energy bin did so in **107 of 126**. Both
predictions passed. Neither substitution reversed the winners of a
matched pair of scents. The native computation fixes this order for
every pair of distinct actions.

## What did the controller see?

The [historical study](../../living/PLAN.md) had 512 assignments, 384
losses before sampling and two further losses before the isolated
assay. Both historical builds agreed on all 128 sampled records. Among
the 126 exposed individuals, all five stocks and six arms supplied
374,161 decisions. The site intervention delivered scents of 1, 65
or 129 before decay. Native feature 8 then read −16 or +16 at 310,688
decisions and zero at 63,473. The 108,766 surviving gathers supplied
updated energy. Another 2,121 gathers ended in death without a private
update.

Across each stock and individual compare switched copies with opposite
food mappings. Both saw the same scheduled scents. At **10,950 paired
choices** through the first unequal intake, opposite current quality
left every feature, private value, score and action unchanged. In 477
stock and individual combinations a gather first delivered different
outcomes. Both copies survived 474 times. Their updated private values
differed 143 times. Only **15** of those updates differed in a sign
read by the motors. Later histories can also differ in actions, health,
location and energy.

## What changed at the same cue?

Use one copy's current physical inputs at a time. Evaluate both scents
under its own private vector and under the opposite copy's vector. In
a separate comparison hold the vector fixed and replace only the
current energy bin. Do both directions. Each of 29,190 shared choice
ticks supplies two contexts, including terminal choices. The reset
control uses only the switched context and the corresponding reset
copy as donor. All 126 individuals have comparisons in both groups.

| Donor and substitution | Contexts | Different winner at either scent | At delivered scent | Rest ↔ gather at either scent | Individuals with a change |
|---|---:|---:|---:|---:|---:|
| Opposite mapping, private vector | 58,380 | 407 | 337 | 146 | 11 |
| Opposite mapping, energy bin | 58,380 | 3,314 | 1,949 | 2,412 | 107 |
| Reset, private vector | 61,949 | 997 | 788 | 650 | 28 |
| Reset, energy bin | 61,949 | 125 | 69 | 91 | 17 |

In the opposite-mapping comparison, hidden values differed in 10,538
contexts and their signs in 1,282. The private substitution changed
a winner in 66 of 27,680 contexts with equal energy bins, 30 of 27,126
with equal raw balances and 28 of 26,994 with all 16 effective inputs
equal. Prior energy can still affect private state. In 552 of the
374,161 observed decisions upkeep crossed a bin edge. The native policy
compensates that charge, so the effective bin uses energy before upkeep.

At the **actually delivered** scent, 20 of the 26,994 contexts with
identical effective features had different actions. Counting each pair
once, these were 10 paired ticks in seven individuals. Requiring the
same raw balance, health, site, stock, fee and recorded features as
well left **nine paired ticks in six individuals** among 13,444 such
ticks. These particular action differences occurred in both physical
recordings. The histories leading to the shared inputs can differ.

The 233,520 private comparison corners include 1,009 tied maxima,
751 rest/gather ties and 22,421 winners other than rest or gather.
These counts can overlap. Throughout the whole recorded assay at least
one private value was at ±1,023 at 49,067 choices. The bound clipped
48,950 updates. The current cue enters after any such clipping. No
observed energy bin reached a clipping endpoint. Of the 407 contexts
with changed winners, 406 changed at a scent with a unique winner in
both settings. Only 21 had a private value at the bound in either copy.

## Why exact preference reversals are impossible

The [choice loop](../../../../../../../engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu)
adds the [private vote](../../../../experience/growth/genome.hpp) to a
linear function of current inputs. For action `a` its score is

    S(a, x, h) = B(a) + w(a) x + 96 Σᵢ sign(hᵢ) m(i, a).

Here `x` is the current scent feature, `h` is the pre-choice private
vector, and `B` contains the other effective features. The score gain
between −16 and +16 is always `32 w(a)`. The difference of those gains
across histories is zero. This also applies to the binary gather-minus-
rest margin. Ties go to the lower index, so rest wins a binary tie.

Suppose action A wins at low scent and B at high scent. If A and B
differ, B must have a strictly greater scent weight. Equal slopes
leave their score ordering and tie priority constant. Consequently
no other history can give B at low and A at high for that controller.
For balanced opposite assignments of the same two target actions,
at most three of four matched corners can be correct. This bound
concerns a single immediate readout under matched cues.

The coarser contrast between gathering and any other action is
different. A [synthetic control](test_native.py) assigns scent slopes
−1, 0 and +1 to rest, gather and one move. At the two private settings
the winners are (rest, gather) and (gather, move). Gathering changes
ends because different alternatives displace it. This was absent in
both historical comparisons. A private vector can still turn a cue
response on or off. Neither that change nor the score bound establishes
whether a multi-step learner could earn a benefit.

## Direct native checks

On the [four earlier fixtures](../../ecology/PLAN.md) both builds
reproduced 11,512 historical choices across all original stocks and
arms. The [observer](observe.hpp) copies the native row inside the
choice function, retaining the already computed private contribution.
It calls the original choice function again on private copies with
the recorded pre-fee balance. No shadow action reaches the world.
The four corners for each intervention share their factual pair of
scents. All six score vectors per context agreed with independent
integer reconstruction from the two strands. At 1,684 opposite
contexts there were 164 differences in private values and zero sign
differences. Private substitution changed no winner. Energy alone
changed a winner in 22 contexts. Neither substitution changed a
winner in the 1,886 reset contexts.

The larger census uses verified recordings from both original builds
and scalar scoring. A second calculation starts from the donor's
observed scores and removes the current feature differences, without
reading private values. The hypothetical corners need not be physically
reachable together. Repeated choices and stocks share their history.
These are assisted CPU fixtures and no new populations were run.

## Reproduce

Run from the checkout root. The first two commands use public records.
For full verification use the private [living recordings](../../living/METHODS.md#reproduction)
in `work`, with both builds complete. Only `--native` rebuilds and
replays the four historical fixtures.

```sh
p=examples.research.duet.autopilot.lifetime.d2.native
python3 -BS -m unittest "$p.test_native"
python3 -BS -m "$p.run"
python3 -BS -m "$p.run" --native --work "$work"
```
