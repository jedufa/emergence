# Late unselected recurrence census

All 256 previously assigned early origins were repeated through the
canonical development route, without selecting entrants for extra
compute. Main completed 3,356,426 physical developmental world ticks
and 1,579,251,471 agent decisions (excluding alternate and private
scoring). All 183 origins extinct before the early sampling tick
reproduced their exact early end-frame and private-prior digests.
The six predeclared alternate developmental receipts matched exactly.
The complete eligible roster, including UID, slot, age and counter
draw, was checked against an independent Philox implementation.
Both native scoring builds and the dense Python oracle agreed on
all 3,384 late scoring records.

| Per fixed sampling time, same 256 origins | Early tick 2,382 | Late tick 57,596 |
| --- | ---: | ---: |
| Living origins with young sample | 73 | 55 |
| Nonempty private circuit | 27 | 47 |
| Active self-link | 3 | 26 |
| Active self-link and at least one active sensory weight | 0 | 17 |
| Changed oldest versus adjacent reading | 39 | 12 |
| Hidden-state difference at 64 under bounded variation | 0 | 2 |
| Changed motor vector at 64 | 0 | 0 |
| Changed winning action at 64 | 0 | 0 |

These are separate fixed-time occupants (not a tracked individual
across generations) from the same origins. Changing prevalence
among survivors is not a causal effect of elapsed development;
extinction and population composition changed. Having both a
self-link and sensory weight does not guarantee they lie on the
same functional path. The motor endpoint is zero even when
continuous-valued hidden differences persist. Neither the old
selected witness result nor the fixed-time samples establish
learning. The sampled individuals' lifetime learning ability is unknown.

Two cases clarify a concrete readout boundary. In origin 1728834538,
agent 160214, the bounded 64-reading continuation changed the private
state from `[-30,-1023,-963,-1023,-1023]` to
`[-35,-1023,-903,-1010,-1023]`. In origin 1729823416, agent
162423, it changed `[-54,-143]` to `[-57,-143]`. Each vector
has the same signs as its counterpart. The existing sign-only
motor readout emits identical adjustments even though state
differences persist. This is a mechanistic observation, not a
claim that a magnitude-sensitive readout would improve adaptation.
It motivates a targeted, priced, matched private readout probe,
followed by a fresh native lifetime test if warranted; avoid
installing a predetermined correct-response pathway.

The [plan](PLAN.md) froze the late observation point and all
assignments after the early pilot. [Raw main](data/main.jsonl),
[alternate subset](data/alt.jsonl), transformed-source manifests and
[summary](data/summary.json) are preserved. Recompute the roster
and native scoring audit from repository root:

```sh
python3 -BS -m examples.research.duet.autopilot.lifetime.longitudinal.run \
  examples/research/duet/autopilot/lifetime/longitudinal/data --mode analyze
```

All six repeat-development keys were predeclared; the other 250
were not repeated in the alternate development build. Private
scoring replay covers every nonempty sampled circuit in both
builds. No extrapolation to the GPU or to lifetime learning.
