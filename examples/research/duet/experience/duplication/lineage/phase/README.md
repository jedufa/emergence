# Does the effective memory delay move with the hazard schedule?

The [earlier study](../function/README.md) found that, on the original
two-phase challenge, the sign of a change in energy two ticks back could
replace the direct vote of the evolved third memory row. This CPU
follow-up changes the challenge after the identical 57,600-tick history
of founder 3957669562. The same five hazard seeds are reused. The
[protocol](PROTOCOL.md) separates the first timing test from a later
test of what the existing hidden values contain.

## Change the schedule, then change the readout

In [the native environment](../../../growth/field.hpp), each site has
a separate hazard stream per phase, refreshed in blocks of eight
visits. With three phases, ticks t and t−3 share a stream. With
four, ticks t and t−4 do. Changing this period also changes block
duration in world ticks and the realized hazards. The risk cutoff
stays at 384/1024 throughout.

The diagnostic arms unconditionally use the ordinary controller for
the first six decisions of an agent's life. From six completed
readings onward they substitute one row's direct vote in eligible
agents. For lag d the vote takes the sign of the balance after the
decision at t−d minus the balance before it. Other votes and hidden
updates follow their usual rules. The 137 eligible agents at the fork
carry the copied input link and express a second difference that
would be impaired by clearing its marked copies. Eligibility is
reassessed in each newborn. Helpers in the first test can read the
observer history even when an agent lacks an appropriate internal
representation.

| Intervention | Two phases | Three phases | Four phases |
| --- | ---: | ---: | ---: |
| Intact | 5/5 | 0/5 | 0/5 |
| Clear sites 31 and 22 once, ordinary scoring | 5/5 | 0/5 | 0/5 |
| Lag 1 | 0/5 | 0/5 | 0/5 |
| Lag 2 | 4/5 | 0/5 | 0/5 |
| Lag 3 | 0/5 | 5/5 | 0/5 |
| Lag 4 | 4/5 | 0/5 | 5/5 |
| Lag 5 | 0/5 | 0/5 | 0/5 |

Counts are fields with living agents after 14,400 challenge ticks.
On three phases lag 3 gave 512, 512, 493, 512 and 512 survivors.
On four phases lag 4 gave 512, 512, 512, 470 and 512. The 60 other
branches on those two schedules all went extinct by tick 1,155.
The two-phase lag 4 also samples the same stream, two visits back.
The six-reading minimum differs from the earlier successful
three-reading lag 2 substitution.

[Direct-vote outcomes](data/direction.csv) and [physical
deletions](data/deletion.csv) include all realized harvest counts.
Positive nonzero harvests represented 82.23% of all nonzero harvests
with the matching lag on each of the two new schedules. Intact values
were 63.02% and 65.96% respectively. The populations, durations and
decision counts differ, so these fractions describe trajectories.
The [private probes](data/probe.csv) retain the earlier test of the
two-tick signal for all periods, including when that signal is out of
phase.

## What is already in the hidden state?

The follow-up separates the number of rows from the information they
carry. For each eligible genotype, expand the ordinary hidden updates
into integer coefficients of the six most recent observations before
clipping. A connection reads another row's **previous** value, so each
new row can extend the deepest nonzero lag by at most one. Taking the
first row that achieves each new lag forms a triangular basis. The
`degree` column counts the span of this basis, with the newest reading
at index one.

The [reader code](readout.hpp) solves a triangular system for the
required difference by integer elimination, then uses the resulting
weights on the **current simultaneous hidden values** and takes the
sign. The weights and divisor depend only on the genome's expressed
graph and the period being tested. They are computed once at entry
or birth and held fixed for that individual. They are never trained,
inherited or selected by observed performance. On every intervention,
a separate check against the actual recorded balances aborts before
scoring on any discrepancy, including those due to clipping. The
observer cannot repair an error, alter eligibility or substitute an
answer. A second implementation multiplies every initial reader back
through the original row polynomials.

| Change ending d ticks back | At least d+1 rows | Exact linear reader | One exact unit |
| --- | ---: | ---: | ---: |
| d = 2 | 137 | 137 | 0 |
| d = 3 | 123 | 96 | 0 |
| d = 4 | 69 | 3 | 0 |

Among the [137 targets at the fork](data/readers.csv), the two-tick
reader is always h₂ − h₁, with rows numbered from zero. For three
ticks, 61 targets use h₃ − h₁ and another 27 use h₃ − h₀. These
are identities in the linear forms of the existing hidden values.
The native scoring rule takes the sign of each hidden unit separately.
The external linear reader therefore changes what the action vote
can use, even though no hidden units are added. It is an experiment
on available information, separate from spontaneous evolution.

| Matched lag intervention | Two phases | Three phases | Four phases |
| --- | ---: | ---: | ---: |
| Observer history for all targets | 4/5 | 5/5 | 5/5 |
| Observer history if width is sufficient | 4/5 | 5/5 | 3/5 |
| Existing hidden values with exact linear reader | 4/5 | 5/5 | 0/5 |
| Same reader with reversed sign | 0/5 | 0/5 | 0/5 |
| Require one exact unit | 5/5 | 0/5 | 0/5 |

Ineligible agents keep their ordinary votes. No eligible single-unit
reader appeared in the relevant mature decisions, so this last arm
exactly repeats the intact outcomes. Across these [75
branches](data/readout.csv), all 54,064,916 uses of a hidden reader,
including reversed votes, passed the full-value equality check before
any sign change.

Three-phase linear readout retained 511, 512, 512, 512 and 512 agents.
All 2,559 survivors had sufficient hidden information for that readout.
On four phases the exact mixture always failed by tick 2,020. There
were just 24,940 eligible decisions during those five challenges.
The width-gated observer retained 512, 512, 0, 0 and 507 agents. **None
of those 1,531 survivors had a linear reader for that change**, even
though each had at least five rows. Likewise none of the 2,518
survivors given unrestricted observer history had a linear reader.
The supply of usable lag information and the number of eligible agents
change together in these tests. They cannot establish that an exact
four-phase reader is ineffective for each individual, or separate
rarity, timing, backgrounds and demographic loss.

## Does the sign gate discard useful information?

The [last comparison](data/signs.csv) reuses the same graph-specific
coefficients. In one arm the motor vote is the sign of the weighted
sum of the hidden values. In the other arm each hidden value first
becomes −1, 0 or +1. Everything else, including the final sign,
is shared. This is a controlled comparison of the order of operations
in one readout. Neither arm changes the genes or trains a decoder.
The native engine also quantizes each hidden value before mixing,
but has its own motor weights and full action comparison.

| Period | Raw mixture, original field | Signs first, original field | Raw mixture, other four | Signs first, other four |
| --- | ---: | ---: | --- | --- |
| 2 | 512 | 512 | 0, 512, 512, 512 | 512, 512, 0, 496 |
| 3 | 511 | 407 | 512, 512, 512, 512 | 512, 0, 0, 494 |
| 4 | 0 | 0 | 0, 0, 0, 0 | 0, 0, 0, 0 |

Each column gives final populations in the same field order as the
earlier results. The sign-first readout preserved three of five
populations on three phases. On two phases each readout lost one
population, on different fields. There is no uniform survival ordering.

### A direct test for lost distinctions

On each measured trajectory we group eligible decisions by individual
and the entire hidden sign vector. We also try grouping by those same
keys plus all 16 effective native inputs, including the energy
feature before payment as seen by the compensated native scores.
For any deterministic lookup, the fewest mistakes possible on the
recorded decisions in a group are its size minus its most frequent
label count. We sum that quantity across groups for the desired
raw vote. For actions we use the full inputs and only decisions
with a **unique** winning score. This allows a different arbitrary
lookup for every individual. These private counts never influence
a choice. A low empirical minimum can arise when identical inputs
recur rarely. The bounds apply to these recorded examples only.

Two [matched examples](data/witness.csv) from the original field
show how a real distinction can disappear. In each pair the same
individual has identical effective native features and identical
hidden signs. The first decision selected gather and the second
selected rest, both uniquely.

| Phases | Agent | Absolute decision ticks | Raw readout |
| --- | ---: | --- | --- |
| 2 | 171460 | 59,134 and 59,136 | h₂ − h₁ went from 21 − 15 = 6 to 1 − 1 = 0 |
| 3 | 171340 | 59,299 and 59,301 | h₃ − h₁ went from 1 − 1 = 0 to 2 − 3 = −1 |

On the original two-phase field, signs alone could not reproduce at
least 227,794 of 6,003,961 raw votes. With all native inputs the
lower bound dropped to 358 votes and 21 of 5,997,668 unique action
winners. On three phases the corresponding values were 163,674 of
6,190,244 votes, 53 votes and 31 of 6,184,461 unique winners. This
proves a loss of distinctions under quantization on these trajectories.
It does not establish that reproducing the exact votes or actions is
necessary to survive.

Pooling the two- and three-phase raw trajectories gives 1,822,442
unavoidable hidden-sign-only vote errors in 53,871,204 eligible
decisions. With all effective inputs, the retrospective minimum is
2,091 vote errors and 296 action errors among 53,812,908 unique
winners. The quantized control had zero unique-action contradictions,
as required by its input rule.

## Reproduce

From this directory, with Python 3 and a C++20 g++ supporting
`-ftrivial-auto-var-init=pattern`, run

```sh
python3 -BS verify.py
python3 -BS verify.py --replay /tmp/duet-phase-new
```

The first command checks the retained tables and paired receipts.
Full replay requires a new output directory. It regenerates two
serial CPU builds in temporary source copies using the existing
opening harness. No production source changes or GPU are required.
Both builds reproduce the historical controls and five archived
state hashes for each of the three studies. All 35 earlier
two-phase challenge outcomes and the five older private probe rows
also match.

The [phase](data/receipts.csv), [hidden](data/readout_receipts.csv)
and [sign](data/sign_receipts.csv) receipts cover raw manifests and
numerical tables. The two builds use different optimization flags
and equivalent opening mating predicates. The sign audit also checks
the joint-input groups two ways, by a lifetime tree and by an exact
list within each monotone age bin. The 210 challenge branches per
build, with repeated history checks, ran 3,117,380 CPU world ticks
across both builds. Every branch starts from the same developmental
history. The study does not estimate how often a new readout would
evolve.
