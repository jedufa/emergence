# Audit the past-balance comparison

Use the repository root, Python 3.10+ and the [main replay
instructions](../../REPLAY.md) for the optional source frames.
The [plan](PLAN.md) fixes the pools, contexts and directions.

```bash
p=examples/research/duet/experience/linkage/pivot
python3 -BS "$p/dissect/analyze.py"
python3 -BS "$p/histories/analyze.py"
python3 -BS -m unittest examples.research.duet.experience.linkage.pivot.histories.test_histories
```

With the earlier `frames` directory, check the raw extraction directly.

```bash
python3 -BS "$p/histories/inputs.py" "$frames"
```

Use `--write DIR` with either histories command to create new input or
report files. Give the analysis command `--data DIR` if its inputs
are outside the default location.

[Extraction](inputs.py) checks the source SHA-256 before reading the
buffers. The frame census counts observations by available history
length. In the balances tables, pool 0 combines all 243 frames. A
nonzero pool contains a single selected founder's frame. Each row
holds one distinct full recorded buffer with multiplicity and a
representative agent, first by seed then by ID. Values are newest
first. An empty field means the newborn has no personal observations.
Never add records from pool 0 and a local pool to get a new total.

[Analysis](analyze.py) projects the buffers onto the number of inputs
available at the selected decision, up to six. It then deduplicates
again, keeping the total count and earliest representative in the
projected group. Within the matched context it requires the original
latest balance. The wider context still includes the latest balance
in the class identity. Both calculations keep the native scores from
the selected agent's actual site and decision.

Each hidden sign vector on the starting controller has exactly one
vector of score contrasts and one winner under fixed native scores.
For a matched starting class, count whether the other controller has
more than one sign vector, more than one score contrast or more than
one winning action. For each kind of split the lexicographically
first pair uses the smallest sequence in its class and the earliest
different readout in that class. Then take the smallest pair across
classes. Recompute every such pair using the separate dense
[decision calculation](../dissect/analyze.py).

| Column | Unit |
| --- | --- |
| records | Eligible observations including repeats |
| distinct | Different projected sequences |
| changed | Sequences where low and high choose differently on that sequence |
| classes | Different pairs of latest balance and starting sign vector |
| multiple | Classes containing at least two distinct sequences |
| signs | Classes split by the other controller's hidden signs |
| contrasts | Classes split by the other controller's score contrasts |
| actions | Classes split by its winning action |

The last three columns count classes once each, irrespective of how
many sequences or agents shared them. A positive `changed` count is
compatible with zero action splits. Adding a constant preference
can change winners without separating histories. A split is a more
specific statement about these two controllers on these particular
inputs. Neither the sampled buffers nor the transfers were independent
random controllers.
