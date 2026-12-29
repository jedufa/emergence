# Older experience changed decisions without a reliable food advantage

[Pre-analysis plan](PLAN.md) · [Counts](results.json) · [Baseline](../value/README.md)
· [D2](../README.md) · [Roadmap](../../../../../../../ROADMAP.md#d2-learning-within-one-lifetime)

**Nine individuals changed a winning action after two identical energy
updates. Seven still showed an effect in the 16-update test.** These
are counts in separate tests with different eligible decisions.
After two updates the original state gave 35 more correct choices and
38 fewer, with another 47 changes between two misses. All 120 changes
were between unique winners. The answer to the planned question about
expression is yes. A benefit from learning the food mapping remains open.

## What was held constant?

The [historical CPU assay](../../living/METHODS.md) assigned 512 origins.
384 lacked a sampled individual and two more were lost before entry.
The 126 entering individuals were each copied into five food supplies
with two opposite mappings per supply. These copies and repeated decisions
are dependent. Both native recordings must match the archived digests.
The new substitutions use a scalar reconstruction on isolated decisions.

At each tick reached under both mappings, take the other copy's private
state from two updates earlier. Feed it exactly the focal copy's last
two energy readings, in order. Offer it all 16 of the focal copy's
current inputs. Only the private contribution to the seven scores may
change. Replaying the focal state through the same updates must recover
the exact original state. Repeat in the other direction. No alternative
actions occur during acquisition or after scoring. Such a history may
be physically unreachable without intervention.

| Common updates | Directed tests | Changed winner | Unique individuals changed | Net correct | Binary energy difference |
|---:|---:|---:|---:|---:|---:|
| 0 | 58,380 | 337 | 11 | +5 | +4 |
| 1 | 57,120 | 261 | 12 | +3 | −29 |
| 2 | 55,862 | 120 | 9 | −3 | −39 |
| 4 | 53,414 | 109 | 8 | +1 | −31 |
| 8 | 48,746 | 97 | 8 | +4 | −15 |
| 16 | 39,956 | 76 | 7 | −3 | −45 |

Net means factual minus substitute. Correct choices gather good food
or rest on harmful food. Energy compares only pairs where both choose
rest or gather, including the unit activity cost. At two updates just
29 changes switched between those actions. Other changes carry no
estimate of energy, movement, survival or reproduction.

Of 125 individuals with two prior readings in a jointly live pair,
16 had a changed private value, 12 a changed sign, 11 a changed
score and nine a changed action. Three gained correct choices and
four lost them. Over the first 16 scheduled opportunities after each
reversal the differences were +2 in 13,008 directed tests and −2 in
9,014. Earlier death limits these denominators. In the scrambled arm
the two-update contrast was +21 over 57,332 tests, using that arm's
actual payoffs. This descriptive comparison does not match exposure
between arms.

Over the same 55,862 tests, immediate substitution changed 331 actions.
Of these 84 remained changes after two common updates and 247 disappeared.
Another 36 emerged only when using the earlier substitution. Intervening
at a different time can reveal as well as remove action differences.

## Did two real histories end the same way?

Require equal last two balances without intervention, plus all current
effective features equal. Just **one of 11,028 paired switched ticks**
gave different actions, also present among 11,022 pairs matching raw
balance, measured features, health, site, stock and upkeep. The two
directed comparisons are one event, before either reversal. The
scrambled arm contained two such pairs.

The switched pair had three equal final balances. A private row negated
its previous value and subtracted the new balance on every update.
While in range a difference therefore flipped sign at every update
without shrinking. At the observed tick the two signs were opposite.
The attack score changed by 192 points and the winner switched between
attempting an attack and resting. There were no neighbors. This produced
one correct rest and no gathering decision. The history effect cannot
establish that the individual learned which scent paid.

## Exploratory mechanism check

After inspecting that pair, I examined rows with a negative self-edge,
direct energy input and no other incoming private connection. On every
changed decision, substitute only these rows at readout and then try
the complementary substitution. At two updates, swapping the alternating
rows alone reproduced 77 of 120 changed switched winners. Restoring those
rows alone recovered 82 original winners. **Both held on 76 decisions
across eight individuals.** They also held on 88 of 120 changed
scrambled decisions. At 16 updates both held for 41 of 76 switched changes.
These are grouped readout interventions with no edits during acquisition.
The other rows may carry an alternating signal indirectly. The test
cannot identify how a circuit evolved or what selection favored.

## Reproduction

From the repository root run the public accounting and small controls.

```sh
m=examples.research.duet.autopilot.lifetime.d2.tails
python3 -BS -m "$m.run"
python3 -BS -m unittest "$m.test_tails"
```

For a full replay provide the two [living recordings](../../living/METHODS.md#reproduction)
using `python3 -BS -m "$m.run" --work "$PRIVATE_DIR"`. The replay compares
both builds to their public hashes, audits every physical trace, checks
the observed example and reproduces all summary fields. The public
tables alone cannot verify the historical trajectories.
