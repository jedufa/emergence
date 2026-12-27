# Moving an inherited output made a useful seven-tick delay easier to find

**22 of 48** populations with the output-moving mutation survived
72,000 ticks. With blank additions **1 of 48** survived. Linking
without moving outputs gave **2 of 48**, and moving outputs with a
width cap of six gave **0 of 48**. The first three comparisons all
passed the [predeclared criteria](PLAN.md). Every population was alive
when risk increased at tick 57,600.

Both the cap and the mutation operator mattered on this task. The blank
survivor shows the necessary path was reachable even without supplied
links. The [construction argument](ACCESS.md) explains one difference
in access. Building a seven-position path can require as few as two
point changes with the move rule, compared with at least eight with
either blank additions or link-only growth. This bound does not explain
the observed survival rates by itself.

The agents started with **no additional memory**. They did start with
a prepared foraging policy, a visible clock, a free ordered circuit
interpreter, and a site sign that predicted a delayed risk. We supplied
the structural operations and the two risk levels. Neither the desired
delay nor the action it should affect was named in the move operator.
The outcome concerns heritable adaptation in this CPU study. It does
not establish open-ended evolution or the origin of a new signal.

## Growth, access and use

These are means across 48 seeds per arm. Width is the larger of the two
physical strand lengths. The silent comparison uses two other inherited
pairs subject to separate resize draws. Width and depth fractions are
taken within each surviving population at the switch. Depth is the
longest structural path from a sensor to contrasting motor outputs.
The signed gathering response uses the last 7,200 mild ticks and retains
all eligible probes, including animals that moved.

| Arm | Mean width | Silent width | Width ≥7 | Depth ≥7 | Origins with any depth ≥7 at switch | Signed response | Mean hard ticks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blank | 4.512 | 3.609 | 24.25% | 2.17% | 7 | +0.329% | 1,155 |
| Link | 5.907 | 3.619 | 42.12% | 14.02% | 31 | +0.404% | 1,489 |
| Move | 6.821 | 3.513 | 58.96% | 45.06% | 45 | +3.057% | 7,161 |
| Six | 4.547 | 3.019 | 0% | 0% | 0 | 0% | 974 |

All 48 move populations reached structural depth seven in at least one
mild-window census. Three no longer had such agents at the switch.
Zero of 8,935,652 late eligible cap-six probes changed a choice at age
seven. In move, 356,177 of 8,937,156 did. There were 306,569 changes
toward gathering under the positive sign and 33,258 in the opposite
direction. Those are repeated measurements. Statistical comparisons use
the 48 paired origins only. The signed response contrast **missed** the
adjusted threshold, despite the depth and survival results.

The same point proposal *rule* applied to every transmitted strand.
Across the mild period the number of births and nonempty inherited
strands differed. A point change can clip, affect an unexpressed address
or be deleted later. A link or transfer is counted on the chromosome on
which it occurred, irrespective of its effect on the controller.

| Arm | Births | Point proposals | On nonempty strands | Actual changes | Additions | Deletions | Links added | Output moves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blank | 8,062,407 | 4,536,811 | 3,355,265 | 3,315,602 | 376,602 | 279,011 | 0 | 0 |
| Link | 8,036,671 | 4,522,553 | 3,469,450 | 3,433,850 | 373,887 | 288,193 | 277,774 | 0 |
| Move | 8,097,899 | 4,554,104 | 3,635,734 | 3,609,007 | 376,719 | 303,247 | 291,873 | 291,873 |
| Six | 8,075,888 | 4,543,680 | 3,612,098 | 3,576,425 | 331,888 | 300,305 | 246,115 | 246,115 |

## Challenge and all ten tests

Each private copy starts from its own intact population at the switch.
Memory updates still receive factual readings. Only scoring changes.
The three single-age substitutions use the same separately keyed fair
sign, which may match the real sign. Later ecology and evolution can
diverge. Counts below are surviving origins out of 48 in each column.

| Arm | Intact | Repeat sixth | Zero before six | Replace age 6 | Replace age 7 | Replace age 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Blank | 1 | 0 | 0 | 1 | 0 | 1 |
| Link | 2 | 0 | 0 | 2 | 0 | 2 |
| Move | 22 | 0 | 0 | 23 | 0 | 22 |
| Six | 0 | — | — | — | — | — |

The following exact paired sign tests exclude ties when computing p,
then multiply by ten, capped at one. Wins favor the first condition.
Every row compares survival unless otherwise stated.

| First | Second | Wins | Losses | Ties | Adjusted p |
| --- | --- | ---: | ---: | ---: | ---: |
| Move | Blank | 21 | 0 | 27 | 0.00000954 |
| Move | Link | 22 | 2 | 24 | 0.000359 |
| Move | Six | 22 | 0 | 26 | 0.00000477 |
| Move depth fraction | Blank depth fraction | 45 | 0 | 3 | 5.68 × 10⁻¹³ |
| Move signed response | Blank signed response | 33 | 14 | 1 | 0.07943 |
| Move | Repeat sixth | 22 | 0 | 26 | 0.00000477 |
| Move | Zero before six | 22 | 0 | 26 | 0.00000477 |
| Move | Replace age 7 | 22 | 0 | 26 | 0.00000477 |
| Replace age 6 | Replace age 7 | 23 | 0 | 25 | 0.00000238 |
| Replace age 8 | Replace age 7 | 22 | 0 | 26 | 0.00000477 |

The planned dependence and selective timing tests passed. A change to
another age can also matter. Replacing age six lost one intact survivor
and gained two others. Replacing eight lost one intact survivor and
gained one other. Ages differ in reach and eligibility. Dependence
during the challenge does not imply the same degree of dependence
under mild risk or at every stage of the lineage.

## One uninterrupted history

Index 0, seed 4140000019, was the first move survivor. Both standalone
builds reproduced its 28 intact windows and the pre-challenge choices
exactly. [Replay instructions](README.md) require no stored population.
In the first eight censuses no agent had structural depth seven.
The first measured responses when the path appeared had the opposite
sign. The table shows selected window endpoints. Net responses are
positive-only gathers minus negative-only gathers.

| Tick | Alive | Depth ≥7 | Net responses | Eligible probes in that window |
| ---: | ---: | ---: | ---: | ---: |
| 19,200 | 512 | 0 | 0 | 61,338 |
| 21,600 | 512 | 4 | −36 | 61,470 |
| 26,400 | 487 | 80 | −89 | 59,966 |
| 28,800 | 447 | 94 | +288 | 61,355 |
| 36,000 | 512 | 303 | +3,371 | 61,797 |
| 57,600 | 512 | 482 | +3,745 | 62,312 |
| 61,200 | 512 | 512 | +10,223 | 60,148 |
| 72,000 | 512 | 511 | +16,743 | 93,150 |

At the first hard decision 473 animals had at least twelve signs.
Flipping one sign with the other eleven fixed changed the following
numbers of choices, from age one to twelve.

| Age | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Changes | 90 | 64 | 78 | 44 | 31 | 20 | 34 | 9 | 1 | 2 | 1 | 0 |

At age seven, 31 favored gathering after the positive sign and two
favored the reverse. More decisions changed at several recent ages.
Immediate sensitivity alone would not have identified the lag most
important for survival. This history lasted all 14,400 hard ticks
after replacing age six or eight. It died after 937 ticks with age
seven replaced, 747 with the sixth repeated and 766 with zero padding.

## Which inherited links still mattered?

The [separate attribution plan](ATTRIBUTION.md) selected the strongest
late response among the 48 move histories, seed 4140930293, index 34.
All 28 rows matched before inspecting the tagged replay. It retained
512 agents, 468 with twelve prior signs. Each eligible agent carried
at least one unedited growth-introduced link. The 4,410 tagged copies
came from 77 distinct insertion events. The eligible agents also held
7,478 other nonzero forward link alleles. There had been 7,021 output
moves in the population before the challenge.

Each intervention alters the two physical strands before expression.
The same native scores and the same 468 agents are used throughout.
The 958,464 age-seven sign pairs per condition are 2,048 matched pairs
for each eligible agent. A separate count uses only each agent's real
other signs. Native C++ decisions matched an independent Python
reconstruction for all 5,750,784 agent × circuit × history cases.

| Links retained | Agents with depth ≥7 | Agents responding to age 7 on any history | Age-7 changes across pairs | Favor positive | Favor negative | Changes with factual other signs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 406 | 380 | 104,784 | 90,592 | 5,759 | 49 |
| Only untagged | 2 | 2 | 128 | 64 | 0 | 0 |
| Only tagged | 60 | 32 | 7,792 | 6,208 | 1,328 | 0 |

In the intact case 42 of the 49 factual changes favored gathering under
a positive sign and four the reverse. Neither set of links by itself
retained those factual switches. Their sizes, signs and roles differ,
and removing an allele can unmask another. Old transfers of output
weights remain in place. These removals establish dependence of these
decisions on the current circuit, without identifying a uniquely
necessary past mutation or testing the survival of the edited animals.
