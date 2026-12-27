# All 22 intact move survivors also survived without new mutations

We asked [after seeing the primary panel](FROZEN.md) whether the
output-moving populations had to discover their strategy under high
risk. **All 22 earlier survivors survived a replay in which new
mutations stopped at the switch.** Four other origins survived as
well. When mutations stopped and the seventh sign was replaced at
scoring, no origin survived.

This makes continued mutation during the challenge unnecessary for
these particular successes. Inheritance, mating, segregation and
selection still operate. The frequencies and combinations of inherited
alleles can change. The experiment cannot show that every survivor
already followed an effective policy at the first high-risk decision.

## Exact controls

We replayed all 48 move seeds, including every earlier failure.
The 24 mild windows and the four ordinary challenge windows matched
in every history, for 1,344 matching rows before analyzing results.
Each new challenge starts from a separate copy of the complete
population at tick 57,600 and lasts up to 14,400 ticks. The seventh
sign replacement uses the existing fair sign at the same decision key.
It can agree with the factual sign. Working history updates retain
the genuine observations.

| Challenge | Survived out of 48 | Mean ticks | Births | Native mutation counter increase | Memory point changes | Growth | Shrinkage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary replay | 22 | 7,160.85 | 870,100 | 6,959,653 | 487,621 | 38,180 | 40,811 |
| No new mutations | 26 | 8,256.27 | 1,015,614 | 0 | 0 | 0 | 0 |
| No new mutations, age seven replaced | 0 | 940.69 | 13,936 | 0 | 0 | 0 | 0 |

In the two mutation-off challenges the observer checked 2,031,228
and 27,872 transmitted copies respectively. Every memory strand and
silent length matched the parental copy it was drawn from. No
point edit or resize was proposed. Each newborn still began with
empty working state. In the [native kernel](../../../../../engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu)
the lifespan limit is 384 plus a value from 0 to 127. The 14,400
high-risk ticks span more than 28 maximum individual lifetimes.
Initial occupants cannot explain the endpoint by simply persisting.

## One planned comparison for this follow-up

With mutation disabled, intact access to the seventh sign won on 26
paired seeds, lost on none, and tied on 22. The two-sided exact sign
test gives p = 2.98 × 10⁻⁸. The replacement changed the score vector
on 773,638 decisions, which need not all change the winner.
The observations are the same 48 origins used in the original comparison.

The four additional survivors were indices 3, 8, 10 and 36. We made
no planned significance test of mutation withdrawal versus ordinary
survival. This difference should not be read as evidence that stopping
mutation generally helps. Index 38, the original survivor with slightly
negative late response, again lasted 14,400 ticks without mutation.
Its age-seven replacement copy died after 1,000 ticks. Weak aggregate
response before a change in conditions can conceal a useful minority,
a different use of the sign, or a favorable combination that arises
through inheritance later. These alternatives remain unresolved.
