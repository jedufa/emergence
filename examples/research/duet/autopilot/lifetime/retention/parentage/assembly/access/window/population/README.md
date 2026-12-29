# A controller returned after 7,686 ticks without a living match

[Registration](PLAN.md) · [Population results](results.json) ·
[Donation distances](AMPLITUDE.md) · [Counts](distance.json) · [Earlier example](../DESCENT.md)

In one selected recurrent population, mutation had stopped and parents
passed intact strands. An exact controller pair disappeared at tick
59,924. It next appeared at 67,610. The two strands reached that
birth through **47 and 44 donations** during the absence. Their
paths passed through 91 different living individuals. Neither path
went through an individual carrying the pair during that interval.

At every boundary in the gap at least 29 living individuals held one
component and at least 16 held the other. The first actual parental
contact that could supply the pair took 5,829 ticks. Three such
contacts failed to supply it. At the fourth contact, two of the
four possible whole-strand donations worked and one was transmitted.
Both chains exceeded the predicted ten links. One matching birth
closed the gap. This is a return of the controller's inherited
coefficients. The prior individual's internal state was never copied.

## Across the whole population

Use all 512 entrants, 43,746 subsequent births and 14,401 completed
population boundaries. A gap requires an entire boundary without
any living match. A type is new here if absent at entry. One
classification uses the unordered full pair of controller sequences.
The other uses the [existing short panel](../../../../../../transmission/PLAN.md)
of six rest-relative motor scores after each of 16 four-reading
histories. This panel has no physical actions or offspring.

| Unit | Types | No return | One return | Multiple | Events | Gaps ≥305 ticks |
|---|---:|---:|---:|---:|---:|---:|
| Entry pair | 484 | 455 | 14 | 15 | 61 | 8 |
| New pair | 696 | 447 | 151 | 98 | 532 | 132 |
| Entry response | 443 | 393 | 25 | 25 | 97 | 18 |
| New response | 557 | 340 | 123 | 94 | 493 | 132 |

**217 of 557 new responses returned** (39.0%). This exceeded the
prediction of at least one tenth. Both classifications had gaps
beyond 305 ticks. At the endpoint 18 new responses were present.
Of those, 13 had previously disappeared. Two remained continuously
after their first return, while eleven had further gaps.

In 474 of the 493 new-response returns, the returning pair had
already occurred. In the other 19, the returning pair was new.
The corresponding counts for entry responses were 74 and 23.
Neither category had mixed simultaneous returns, so both types of
reappearance occurred as predicted. A new combination can restore
the same short-panel output. The [longer test](RICHER.md) asks how
much of that similarity persists.

## Did the returned copies descend from a prior match?

For the first return of each new exact pair, trace both inherited
slots backward. In 176 of 249 first returns neither physical copy
passed through an earlier match of that pair. In 34 just one did.
In 35 both passed through a common earlier match, and in four they
passed through different earlier matches without a shared one. Both
predicted extreme cases occurred. Common ancestry through unrelated
slots does not enter these counts.

All 436 returns of pairs with different strands had two separate
potential donors for the entire gap. This follows mechanically from
whole-strand inheritance. The two returning lineages cannot have been
in the same individual at a boundary without the pair already being
present. With identical strands the two future donations can instead
descend from one copy. Of 96 such returns, 41 had a shared path during
the gap. In 34 of those another donor was available throughout. Seven
lacked a second holder at some point.

## Waiting for a suitable contact

Each row counts return events. Two extra simultaneous births gave 534
returning individuals in 532 events. A first opportunity is the first
tick with any recorded parental contact able to produce the pair.
No ordering is imposed on contacts within a tick.

| New pairs | Returns | At first opportunity | Earlier missed contacts | Multiple contacts at return |
|---|---:|---:|---:|---:|
| Different strands | 436 | 205 | 566 | 6 |
| Equal strands | 96 | 28 | 193 | 1 |
| Combined | 532 | 233 | 759 | 7 |
| Subset with gap ≥305 | 132 | 35 | 315 | 1 |

The majority prediction failed. Just 233 of 532 (43.8%) returned
at the first possible contact. For the 61 other events involving
entry pairs, 29 returned at the first opportunity. At the endpoint,
678 of 696 new pairs and 483 of 484 entry pairs were absent. This
right censoring prevents any claim about their future return.

The same archive supplies all events. The results describe recurrence
in a finite inherited repertoire with no further mutation. They do
not establish that an individual learned, that a response was adaptive
or that its return was favored by selection.

## Verify

Use the [unchanged historical recordings](../README.md) outside the
checkout. Occupancy calculated forward must agree with the union of
all recorded lifetimes. Death at the same tick as a replacement
cannot create a spurious gap.

```sh
m=examples.research.duet.autopilot.lifetime.retention.parentage.assembly.access.window.population
python3 -BS -m unittest "$m.test_population" "$m.test_distance"
python3 -BS -m "$m.run" --work "$work" --observations "$observations"
python3 -BS -m "$m.distance" --work "$work" --observations "$observations"
```

## Where the investigation went next

* [Before and after the same disappearance](function/README.md).
  Twenty-one new exact controllers showed a delayed effect on
  decisions in both occupied episodes. [Two separate lives](function/TWO_LIVES.md)
  had changes in opposite directions and a [shared sixfold
  response](function/MECHANISM.md) in one internal row.
* [Beyond the short response panel](RICHER_RESULTS.md).
  Of 42 returns through new pairings, 40 have [exact score
  equivalence on positive histories](TERMINAL.md). The other two
  have [distinguishing inputs](REDUCED_RESULTS.md).
* [Which missing pair will return?](local/RANKING.md) Counting nearby
  carriers improved the ranking over total abundance. Check [all
  start times](local/PHASES.md), [equal carrier counts](local/MATCHED.md)
  and [the other 15 populations](lost/spatial/README.md).
* [How did carriers meet?](local/README.md) Physical adjacency
  accounts for a large shortfall relative to a shuffled reference.
  [Matching actual parental participants](CONTACTS.md) also gave far
  more potential encounters than were observed.
* [Siblings](SIBLING_RESULTS.md) did not show a stable reproductive
  advantage for new response patterns. [All 15 entrants that later
  died](lost/README.md) also reassembled a previously lost controller.
