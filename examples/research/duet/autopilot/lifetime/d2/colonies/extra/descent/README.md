# An evolved response appeared, disappeared and returned twice

[Mixed study](../MIXED.md) · [Line and actions](ancestry.json) · [Audit](audit.py)

The uniform endpoint draw in active mixed pool **5000345** implemented
the target for every positive interruption length. This retrospective
case study selected it for that reason. It is one draw from one pool,
not an independent efficacy estimate.

## How did the lineage get there?

In the active population the first exact birth occurred at tick 14,103.
There were 7,260 births carrying the behavior among 301,346 births,
including unchanged copies. Sixteen of the 256 final occupants were
exact. All sixteen descended from founder slot 126. Eight apiece came
from two separate, uninterrupted runs of the trait beginning at ticks
63,826 and 64,978.

The sampled member of the latter group descended **916 generations**
with 98 inherited single-bit changes. Its first exact ancestor appeared
at generation 404. Five individual edits switched the trait on or off.

| Generation | Tick | Bit | After a harmful gather, destination changed | Exact after edit | Short failure example on the failing side |
|---:|---:|---:|---|---|---|
| 404 | 29,471 | 33 | 0 to 2 | Yes | ab.a |
| 430 | 31,723 | 13 | 1 to 3 | No | a.a |
| 501 | 36,469 | 37 | 3 to 1 | Yes | Aa.a |
| 502 | 36,496 | 57 | 2 to 0 | No | A.b.a |
| 908 | 64,978 | 13 | 3 to 1 | Yes | a.a |

Here a and b are negative and positive scents. Capitals mean paying
food, lowercase means harmful food and a dot means a blank. The first
mismatch occurs at the last symbol. The verifier follows every signed
offer and both possible qualities and permits arbitrary positive blank
runs once food has appeared. It explores reachable pairs of controller
and target states with a flag for whether a gap has begun. Exact refers
to decisions before physical truncation, not universal survival.

In the endpoint, states 0 and 2 prefer negative scent, while 1 and 3
prefer positive. Signed food sends the cell to 2 or 1. The first blank
maps 2 to 3 or 1 to 0. Further blanks preserve 3 and 0. So changing
a destination between 0 and 2 preserves the immediate preference but
changes whether the next blank will flip it. The same applies to 1 and
3. Reversing any one of the four distinct edits in the endpoint breaks
the rule. Restoring the bit recovers it.

The successful edit at bit 33 had already appeared at generation 10,
when it was insufficient. It disappeared at 17 and returned at 404.
The founder and endpoint differ in 20 transition bits and share their
action rows. Eight changes specify a gain while resting, impossible in
this ecology. Among all 4,096 combinations of the other 12 observed
changes, **only the complete set works** with the remaining founder
bits unchanged. That is a restricted dependency, not a global minimum.
The edits accumulated across births. Restricted combinations tell us
nothing directly about selection for each step.

## Did this cell actually use its memory?

The sampled cell was born at the end of tick 65,454. Its observed
82 ticks included 60 signed decisions, 52 correct choices, four harmful
gathers and ten gaps. It was still in the last gap at the cutoff,
alive with 37 energy and no offspring yet.

At each of the nine resumptions I compared the actual action with
a detached decision from the state held just before that gap.
Every blank would still be a rest. All nine choices changed.
The observed state gave **eight correct choices versus one**. Its
immediate energy differences summed to +55 over those separate
decisions. Each comparison starts anew on the actual path. They do
not represent a cumulative energy or survival difference between lives.

Crucially, none of the four individual crossing-bit flips changed
any action on this short realized tape. The sequences exposing their
failures were possible but had no impact here. State retention on
this tape and exact behavior on all tapes are different findings.
A rule that reverses belief at a gap can still be wrong because the
environment sometimes changes again before the next offer.

## Reproduction

From the repository root use the following commands. The last requires
g++ and builds a temporary instrumented copy of the experiment.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.extra.descent
python3 -BS -m unittest "$m.test_descent"
python3 -BS -m "$m.audit"
python3 -BS -m "$m.audit" --replay
```

Replay verifies the complete mixed archive digest, then requires all six
checkpoint lines of this pool, including both arms and every resident,
to match byte for byte. It checks every birth link, the sampled cell's
actual decisions, the reconstructed edit chain and the final residents.
No diagnostics affect birth, action or selection. The compact audit keeps
the graph and six-line digests. Edit rows list generation, birth tick
and bit. Group rows list founder slot, most recent uninterrupted gain
tick, birth index and final count. Life rows list tick, scent, hidden
paying sign, starting energy, private state, gather and net change.
Only replay rebuilds the full graph. The fast checks use the saved line.

To inspect the 82 recorded ticks and the nine paired choices offline,
use the same module prefix with a new output file. The viewer embeds
only the observed life and the pre-gap comparison on each return.

```sh
work=$(mktemp -d)
python3 -BS -m "$m.view" "$work/after-the-pause.html"
python3 -BS -m unittest "$m.test_view"
```
