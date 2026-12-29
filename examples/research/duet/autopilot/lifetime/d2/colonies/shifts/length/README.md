# Two colonies evolved a rule that survives any number of blank ticks

29 December 2026 · [Plan](PLAN.md) · [Measurements](results.json) · [Independent minimal machines](certificates.json) · [Actual ancestors](descent/README.md) · [Timing audit](../noise/boundary/README.md)

A pause can last one tick or a hundred. A useful strategy can change
its prediction on the first blank and then leave it alone. We found
**13 carriers in pool 9000263 and 55 in pool 9000409** whose complete
reachable behavior matches this strategy. These were the only two
populations among 512 assignments at the endpoint. Neither supplied
a matching uniform draw. No representative from the masked four-state
branch can implement the full six-state behavior.

## Check the capability before interpreting its frequency

The original test compared each candidate with a reference machine
through every reachable state pair. The [separate check](certify.py)
constructs the observable transition graph directly, refines equivalent
states to a stable partition and compares the resulting minimized
graphs. It checks every possible signed start, each subsequent paid
or harmful meal, all rests and any number of blank ticks. These are
claims about the action rule conditional on being alive. A sufficiently
long interruption kills a physical cell.

Of 48,077 distinct pool and genotype pairs, 15,928 had at least three
action rows preferring each sign. Fewer cannot represent the target.
Both checks agreed. The 68 exact residents represented 21 distinct
pool and genotype pairs. All 21 yielded exactly six reachable states
and six distinguishable behaviors. On a new challenge every matching
genotype in the first pool scored 2,896 correct returns out of 3,072.
Every match in the second scored 2,900. The two starting orientations
explain the difference. Their simple adaptive equivalents tie them.
This is selected capability. No claim concerns 68 independent origins.

The [ancestral replay](descent/README.md) identifies two independent
changes that stopped repeated updates. In pool 9000409 a cell kept its
state over five blanks and avoided a harmful meal at tick 12,323.
The new self-connection did nothing on one- or two-tick gaps. In
both lineages the final edit needed for exactness came later.

## How did the typical draw perform?

Of 512 assigned populations, 457 survived the unselected warmup
and 447 were occupied at the end in both arms. With eight rather
than four accessible states, 273 pools produced more births and
175 fewer. The other 64 tied. The active branch produced **3,962,468
more births**. That prediction passed with p = 0.00000422.

On unseen durations of 3, 6 and 9 ticks, 155 active draws performed
better on first returns, 234 worse and 123 assigned starts tied.
The total difference was **63,259 fewer correct returns** and
246,894 less energy. The accuracy prediction failed in the opposite
direction. Just 6,199 active copies of 28,608 reached the end versus
8,256 with the high bit masked. Three active draws passed the nine
finite repeated-history tests versus none masked. No draw reproduced
the complete rule. A finite probe can give credit to a shortcut.
The [matched-time tests](cycles/README.md) distinguish extra delay
from the unusual set of lengths we held out.

## What repeated?

The [independent cohort](repeat/README.md) produced 21 exact residents
in one more origin. Births again increased while first-return scores
fell. The [distribution intervention](coverage/README.md) removed most
three-step shortcuts and helped at six and nine ticks. At seven and
eight ticks the older populations did better.

## Reproduce

Use the repository root. The [replication](repeat/PLAN.md) uses new
origins and a new test seed. For the original cohort use these commands.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.length
d=examples/research/duet/autopilot/lifetime/d2/colonies/shifts/length
python3 -BS -m "$m.generate" original --jobs 4
diff -qr original "$d/ledger"
python3 -BS -m "$m.analysis" original | cmp - "$d/results.json"
python3 -BS -m "$m.certify" original | cmp - "$d/certificates.json"
```
