# Can a single birth change the founder bottleneck?

**Yes, briefly.** Changing the gain of one child enabled a grandchild
in 17 of 2,048 matched starts with every other agent kept at the original
gain. No population persisted through step 2,400. The new mutation
opportunity could overcome the first reproductive barrier, yet a
self-sustaining population remained out of reach in these runs.

## Which experiment this is

This [descriptive pilot](PLAN.md) reuses the 2,048 seeds from the
[constant-gain study](../bias/PLAN.md). Founder rows are byte-identical to
the native W32 initializer. Each founder uses the original gain 32 for
its entire life. In this experiment a child can inherit and mutate that
gain on a separate scalar. The native policy genes still undergo ordinary
transmission and mutation. The added circuit starts at width zero. All
worlds use the experimental CPU ecology from the first step, including
an energy requirement of 60 to mate, both parents paying 15 and the child
starting at 30. The pilot observes only the first 2,400 ticks at mild risk.

The design followed inspection of the constant-gain results. We wrote
the plan before running this pilot. The commit containing it and the
simulator, 021e0fc, came after the pilot started. No estimates below
constitute an independent confirmation.

## A family that depended on the founders

Each origin had at least one birth in every condition. In the zero-supply
control, **all 15,312 births came from the same two founder IDs, 3 and 4**.
The [initializer](../../../../../engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu#L1805-L1833)
places them side by side, gives each 300 energy and sets both copies of
their rest intercept to 100. Their children inherit that strong preference
unless mutation changes it. Rest by itself cannot take a child from
30 to the 60 required for mating.

| Redraw probability per birth | Births | Nonfounders who reproduced | Worlds with a grandchild | Worlds reaching generation 3 | Alive at 2,400 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 15,312 | 0 | 0 | 0 | 0 |
| 1/64 | 15,378 | 2 | 2 | 0 | 0 |
| 1/2 | 17,242 | 37 | 36 | 1 | 0 |
| Single child only | 15,802 | 17 | 17 | 0 | 0 |

All 2,048 origins enter every row. Each grandchild count is also the
number of paired wins over the control. There were no losses. The low
supply made 236 redraws and changed 205 donated values in 196 worlds.
High supply made 8,631 redraws and changed 7,541 in 1,997 worlds.
Values of 1 and 2 accounted for 34 of the 37 new high-supply parents,
with one at 0 and two at 4. Every successful nonfounder in both
inherited arms had personally received a changed value.

**No two nonfounders mated.** In the low and high arms respectively,
5 and 29 children received a nonstandard gain intact without redraw.
None of those children reproduced. The sole third-generation case,
seed 3362396025, shows what can look like transmission of a solution.
Founder 3 mated with its child 257 and later with grandchild 268.
Their gains of 2 and 1 arose from separate redraws. Child 271 inherited
gain 2 unchanged and left no offspring. This population died at step 767.
Across all arms the latest extinction was step 830. No birth produced
even a one-unit input path to a motor contrast.

## A single sufficient change

For each high-supply history we isolated the first actual departure from
32, and reran that change alone. The 51 histories without one retained
the control result. In all 17 successful reruns the targeted child itself
became a parent. This tests a one-birth perturbation and deliberately
disables transmission.

The first successful isolated case, index 41, seed 3301343652, had
UID 257 born at step 1 with gain 1. Its two rest intercept alleles
still read 100. Their initial score contribution fell from 3,200 to 100.
Every other intercept in this child used the same rescaling. No energy
threshold was installed. The child had no extra memory loci.

The [witness replay](witness.cpp) reconstructs the decision at each step
the child completed alive. Through its first payment, applying gain 32
to those same local states picked rest 72 times. This comparison holds
the realized history fixed. With gain 1 the earlier choices included 20
gathers. The child earned 90 units, lost 30 to spoilage and spent 22 on
actions. Its starting 30 became 68. At step 73 it rested next to its own
parent, UID 3, and paid 15 to help produce UID 262. The same pair had
children again at steps 81 and 97. The world died at 508. In the original
high-supply arm 262 received gain 1 by direct copying, then had no children.

## Limits

The redraw list gives **six of eight entries below 32**, including an
option to remove all intercept contributions. Replacing a gain on half
of births is an extreme intervention. Reproduction here relies on
the particular native initializer, continued access to compatible
founders and, in some cases, unrestricted close-kin mating. These
observations do not establish the evolution of memory or explain a
specific historical GPU trajectory.

## Reproduce

From the repository root with Python 3.10+ and g++ supporting C++20, use
a new output directory. Set `baseline` to the archived bias.csv file.
The optional `--bias` check compares the unperturbed controls to that file.
No GPU, NumPy or extra packages are needed.

```sh
d=examples/research/duet/experience/inherited
out=$(mktemp -d)
python3 -B "$d/test_inherited.py"
python3 -B "$d/study.py" "$out"
python3 -B "$d/score.py" "$out" --bias "$baseline"
python3 -B "$d/score.py" "$out" --check --bias "$baseline"
g++ -std=c++20 -O3 -fno-strict-aliasing -DDUET_UNITS=2 "$d/witness.cpp" -o "$out/witness"
"$out/witness" > "$out/choices.csv"
```

For just the selected matched set, run `python3 -B "$d/study.py" "$out/case" --one 41`.
Scoring expects the full panel. `births.csv` gives one row per birth,
`windows.csv` one row per simulated first window. Rates 0, 16 and 512
are redraw probabilities in 1,024ths. Rate −1 marks the isolated
first-departure diagnostic. Origins without such a departure reuse their
unchanged run for that diagnostic. Its donor and draw columns are recorded
for comparison only. It has no redraw or inheritance operation.

`origins.csv` includes every matched origin. `effects.csv` reports paired
counts against zero supply, and `gains.csv` reports counts by the child's
own gain. The scorer reconstructs every gain draw with the independent
[Python counter implementation](../crosscheck/test_diploid_oracle.py).
It verifies parent IDs, gains, early matching and breeder counts. Birth and
mating steps start at one. The development check used seed 1050000013.
All 2,048 baseline windows matched the gain panel on shared measurements,
excluding disabled probe counters. There were no simulation failures
or replacement origins. The 8,141 simulated windows include the 1,997
isolated replays. The 51 reused controls appear only in summary counts for
that diagnostic.
