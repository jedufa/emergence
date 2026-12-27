# Can an unchanging mating rule help independent founders?

The [screen](PLAN.md) loosened a constraint briefly and then restored
it by the clock. In 256 independent starts, 66 survived 4,800 ticks with
a 2,400-tick opening versus one without it. The [fresh panel](LONG_PLAN.md)
is running. In its first 32 origins some populations reached 57,600
steps but none yet reached 72,000. The present test has new origins and
no results yet. Its purpose is to remove human scheduling from the
mating rule throughout life. There will still be a scheduled environmental
challenge.

## Fixed panel

96 seeds 4190000093 + 10513*i for i from 0 to 95. Use the independent
setup of the screen with empty added loci, unselected random policies,
all seven actions, native sites and traits, energy 30, a six-unit ceiling
and individual fees of one with probability width/128 throughout. Preserve
the same mutation operators, delay 2, interleaved food histories, mate
requirements, tie rule, birth sites and energy accounting. Use mild
risk 144/1024 for 57,600 ticks and higher risk 384/1024 for 14,400 further
ticks. No reseeding, clock-dependent mating law, response to an observer,
extra policy input or change in storage price.

A resting parent is always action-eligible. Each gathering parent is
action-eligible if at most K of its four cardinal neighbor sites are
occupied immediately before mate choice, after moves and deaths, before
any births on that tick. Test K in {0, 1, 2, 4} in every seed. K=0 is the
ordinary law since a mate must occupy a neighbor site. K=1 requires
that the mate is the only neighbor of each gathering parent. K=2 permits
one further neighbor. K=4 never restricts a gatherer by crowding. A
parent's actual action and energy costs remain. The degree constraint
applies to each parent separately, whether or not its gather was
productive.

## Decisions

Retain zeros after extinction and all matched origins. Record survival
at 4,800, 57,600 and 72,000. Separately from each intact history run two
private copies starting from 57,600, one keeping only two recent
balances and repeating the older to pad, one substituting the second
balance for the third only when scoring. Neither changes fees or feeds
back into the main history.

Use 21 two-sided paired sign tests, dropping ties and multiplying p by
21. Require the predicted positive direction and adjusted p below 0.05.

* K=1, 2 and 4 each minus K=0 at each of the three checkpoints, nine
  tests. Require the first two checkpoints for improved establishment,
  all three for improvement through the challenge.
* K=1 and 2 each minus K=4 at each checkpoint, six tests. A late
  advantage of spatial restriction over unrestricted gathering requires
  a pass at 72,000. A gain only at an earlier endpoint does not suffice.
* For K=1, 2 and 4, intact minus each private copy at 72,000, six tests.
  Require both within a rule for a survival dependence on deeper history.

Describe eligible and blocked gathering opportunities with denominators,
realized births by parental action, founder ancestry, turnover, memory
width and depth. Distinguish repeated local observations from independent
origins. A gatherer missing any neighbor cannot reproduce, regardless of
the law. A possible pair before site competition need not have chosen each
other. Avoid gain-probe comparisons since gathering parents also paying
15 are omitted from pure food observations, potentially in every interval.

## Integrity and replay

Audit actual local degree and energy payment at reproduction. Compare
K=0 against the ordinary implementation and all four rules against a
separate predicate implementation on seed indices 0 and 48. Include
exact counts, all extinctions and any null or negative tests. Rerun
identical inputs after any implementation fix.

For one independent uninterrupted example without private copies, prefer
a 72,000 survivor under K=1, then K=2, then K=4, then K=0. If none is
available apply the same order at 57,600, then 4,800, then all starts.
Within this fixed stratum choose the seed with the smallest SHA-256
digest of its decimal digits without whitespace. Do not select by
memory, ancestry, behavior, later success among ties or a manual seed
index. Recreate its intact history from time zero with both builds and
compare measurements and state and event records. No example contributes
additional evidence for panel effects.
