# How many point changes does a seven-step path require?

A width cap and a mutation barrier make different predictions. At a
width of six, the ordered circuit cannot directly score the seventh
sign. At twelve it can. Whether it finds a useful path depends in part
on which edits the engine offers on the way there.

These are exact minima for the [operators](operator.hpp) and
[register](register.hpp) in this study. Count distinct actual memory
point changes in the ancestry, starting with empty chromosomes.
Additions, supplied links and output transfers are counted separately
from point changes. Let `d` be the desired depth, from one through
the chosen cap.

| Expression and growth | Minimum point changes | At depth seven | Minimum additions |
| --- | ---: | ---: | ---: |
| Blank additions | d + 1 | 8 | d |
| Link to a row with motor contrast | d + 1 | 8 | d |
| Link and move that row's outputs | 2 | 2 | d |
| Supplied ordered register | 2 | 2 | d |

## Lower bounds

A direct effect of sign age `d` on a motor contrast in this ordered
graph requires a path through `d` distinct positions. Enter at a
nonzero sensor, take `d - 1` forward edges and leave at a row whose
coefficients differ between actions. Diploid summation can cancel an
edge but cannot make a nonzero edge from two zeros. At least one strand
must have reached width `d`, requiring that many successful additions
somewhere along its ancestry. These conditions concern the **direct**
effect with the body and site held fixed. The native body or location
could also carry information about past events.

* **Blank.** Every required edge, the sensor and a terminal motor
  coefficient have distinct addresses, all initially zero. Each needs
  at least one point change.
* **Link.** A growth event can supply an edge. To do so it must have
  found an unequal motor row at the source, requiring a prior point
  change there. Each source row along the path is distinct, and none
  is its terminal row. So each edge still costs at least one distinct
  point change, either in the link address or in its source's motor
  row. No outputs move under this rule.
* **Move.** One motor change can now be reused along a path. Neither
  an input nor an initial motor contrast can be created by copying
  zeros. Two changes remain necessary.
* **Register.** The line of copies is a permanent interpreter rule.
  The input still starts disconnected and the motor rows still start
  at zero. Each must receive at least one point change.

## Matching constructions

On one strand with an empty partner, add the first unit and set its
sensor to +1. For blank and link growth, add each successive unit and
set its forward input from the preceding unit to +1 with a point edit.
The link operator stays idle because there are no motor outputs yet.
Finally set the gather coefficient on the last row to +1. For move,
set that coefficient on **the first** row before further growth. Let
the operator pass it along one position at a time. For the register,
grow to the desired width and set only the final gather coefficient.
Each step can occupy its own transmission.

The `minimum_routes` fixture in [check.cpp](check.cpp) constructs all
four cases at every depth from one through twelve. For each of 4,096
possible input histories per case it checks the exact score adjustment.
Only the gather score changes, by +96 or −96 according to the requested
sign. The native score can still dominate this adjustment.

This is a reachability argument. It does not estimate the probability
of taking a path, maintaining it through mating, or being selected.
For example, even with a fixed number of point proposals per strand,
the probability of proposing one particular existing address drops from
`(288/1024)/10` at width one to `(288/1024)/112` at width seven and
`(288/1024)/252` at twelve. The probability of retaining a useful
change can be lower still. A two-change route can lose to an eight-change
route if its intermediate policies fare worse in the population.
