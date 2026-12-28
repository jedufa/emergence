# What did the shorter commands save?

28 December 2026. A repeat workflow returned **847 ordinary text tokens**
across nine routine answers. The previous commands returned **1,680**
for those tasks. The difference is **49.6%**. Comparing with the larger
raw inputs gives **93.2%**. These measurements cover the bytes sent back
by tools. The effect on an entire agent session remains unknown.

## Keep the baselines separate

The first measurement used the checks and default commands at
[5c9f2b0cd046](https://github.com/jedufa/emergence/commit/5c9f2b0cd04609d8a1383fa90b51905b2b77f98b).
The second used the same raw source baseline and the same nine questions
during this branch's development, after the matched study. The default
and repeat columns came from that second run. Each entry counts tokens
in the complete response, including the final newline, using ordinary
o200k_base segmentation. The capture files, including file names, Git
identities, timestamps and status, can vary between runs.

| Question | Raw inputs | Previous tools | Current default | Repeat or brief |
|---|---:|---:|---:|---:|
| Restore context | 1,101 | 596 | 588 | 47 |
| Find evidence | 1,465 | 184 | 184 | 184 |
| Find affected code | 138 | 124 | 124 | 31 |
| Analyze a published comparison | 1,694 | 150 | 150 | 150 |
| Reserve and verify assignments | 4,897 | 227 | 226 | 226 |
| Locate a controlled discrepancy | 2,830 | 168 | 186 | 186 |
| Poll an unchanged campaign | 80 | 84 | 83 | 5 |
| Run a successful test suite | 195 | 109 | 105 | 13 |
| Check a matching Git revision | 53 | 38 | 38 | 5 |
| **Total tokens** | **12,453** | **1,680** | **1,684** | **847** |
| **Total UTF-8 bytes** | **31,518** | **6,195** | **6,172** | **3,061** |

The previous outputs are a separately captured run. Use the same checkout
for the defaults and brief outputs to isolate the choice of flags.
The short column assumes a previously reviewed briefing, an existing
status snapshot, a successful check and permission to save private receipts.
There is no saving on the four unchanged modes. The diagnostic now spells
out the limits of an equality check. The default poll alone can cost more
than reading the small status fixture. The large planning and diagnostic
inputs account for much of the raw total.

The raw inputs are the live section of the handoff, literal evidence and
include searches, published summary tables, assignment and manifest
files, two synthetic traces, status JSON, ten verbose overnight tests
and a pair of disposable Git revisions. The last five tasks use fixtures.
Some files contain more than the answer requested. A carefully targeted
manual query could cost much less. The nine checks exercise the specific
questions and are not a general test of information equivalence.

## Real scientific checks outside that total

| Question | Reference tokens | Returned tokens | Reduction |
|---|---:|---:|---:|
| All six matched comparisons and descriptive checks | 1,684 | 783 | 53.5% |
| Recheck an unchanged scientific briefing | 2,188 | 56 | 97.4% |
| Explain one named historical birth | 16,548 | 611 | 96.3% |

- The [matched comparison](../../examples/research/duet/experience/duplication/delay/matched/README.md)
  uses the retained numerical summary as reference. The command recomputes
  the audit before reporting sign counts, histograms for both interactions,
  effects, probabilities, all assigned cases, early losses and exceptions.
- The memory row compares the full 22-record briefing then available to
  the result of restoring an unchanged checkpoint. When the preceding
  20-record checkpoint was restored, the update exposed two added
  records, the revised hypothesis and next step and the earlier priority.
- The [birth investigator](../../examples/research/duet/autopilot/README.md)
  ran twice on the CPU for founder 2297014846. One run stopped after
  survey and resumed. The other used `investigate birth ROOT --replay`.
  Both reproduced the report, audit and receipt byte for byte. The report
  SHA-256 was `b2651b7c0c72be6856a2fe3312f046499ea289aae28fef50e6c290db193ccc82`.
  Changing an outcome in a private copy caused an audit failure.
  The compact answer for child 174285 preserved all six endpoint counts,
  the adjacent tick control and the absence of a full match in four other
  fields. Zero alternate fields were eligible for the targeted rescue.
  Other cases need separate review. This historical replay adds no new
  founder to the matched panel.

## What remains unmeasured

| Target | Interpretation |
|---|---|
| 80% less routine input | 93.2% for this raw-to-brief comparison, 49.6% against the previous tools |
| 90% less repeated context | 92.1% for the unchanged restart against the previous command |
| 60% less overall research usage | Requires complete matched sessions |
| 50% less overall engineering usage | Requires complete matched sessions |
| 2–3× accepted science per allowance | Requires measured allowance and reviewed acceptance |
| Zero critical evidence loss | All specified checks passed. Broader coverage requires independent review. |

Counts omit prompts, reasoning, follow-up reads, setup, caching, failed
attempts and retries outside each measured response. Use
[the evaluation guide](EVALUATION.md) for whole-task measurements.
The evaluator's tests use synthetic sessions only. Unmeasured costs and
misses must not be recorded as zero.

## Reproduce

From the repository root in a complete clone, start with a new private
directory. Supply your own local vocabulary. The optional Node tool
checks its SHA-256 against the [pinned published digest](output_tokens.mjs).
The command performs no fetch or model call.

```sh
work=$(mktemp -d)
base=5c9f2b0cd04609d8a1383fa90b51905b2b77f98b
git worktree add --detach "$work/previous" "$base"
(
  cd "$work/previous"
  python3 -BS -m tools.eiel assist --full benchmark --capture "$work/first"
)
node tools/assist/output_tokens.mjs "$EMERGENCE_O200K_BASE" "$work"/first/*.after.json
python3 -BS -m tools.eiel assist --full benchmark --incremental --science \
  --baseline-ref "$base" --capture "$work/current" --vocabulary "$EMERGENCE_O200K_BASE"
```

The previous file glob is alphabetical. Match tasks by name. Add
`--birth-root ROOT` to the last command for the prepared historical
replay described in [the guide](README.md). Capturing that comparison
copies the private report, so keep the entire directory private. Omit
`--vocabulary` for byte counts without Node. Inspect report.json, which
includes each response digest in full mode. The handoff and review grow as
science advances. Recheck the scientific questions after each update.
