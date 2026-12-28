# What did the shorter commands save?

On 28 December 2026, the integrated repeat workflow returned **851
ordinary o200k_base tokens** over nine routine tasks in each of three
runs. Previously the tools returned **1,680**. That is **49.3% less**.
Compared with the raw inputs it is **93.2% less**. The first briefing
now contains more information and costs more. Whole-session token use
and allowance have not been measured.

## Final comparison after the new science and roadmap

The checks ran from a fresh checkout with the pinned CPU replay prepared.
The same nine task definitions and [raw source baseline](https://github.com/jedufa/emergence/commit/5c9f2b0cd04609d8a1383fa90b51905b2b77f98b)
were used for each run. Numbers include the complete serialized responses
and their final newline. The previous tool measurement came from that
earlier revision and was captured once. A [further check](https://github.com/jedufa/emergence/commit/5178a80d37f07e53d9e921c70092fd520cc13a86)
after integrating the Autopilot guidance returned 12,455 raw, 1,810 default
and 851 repeat tokens. All 19 checks passed. These measurements preceded
a wording clarification in the handoff and one scientific memory record.

| Run | Raw inputs | Previous tools | Current default | Repeat or brief |
|---|---:|---:|---:|---:|
| 1 | 12,455 | 1,680 | 1,821 | 851 |
| 2 | 12,449 | 1,680 | 1,814 | 851 |
| 3 | 12,455 | 1,680 | 1,814 | 851 |

All nine routine checks passed in each run. The same saved briefing,
status and successful-check assumptions apply as below. The median full
default cost rose 8.0% relative to the previous tools. The startup
answer alone rose from 596 to 714 tokens with the research goal, findings
and next steps. For an unchanged snapshot, `resume --restore FILE --delta`
alone returned 51, down **91.4%** from 596. The recommended restart also
includes `memory --restore FILE` and `tracks`. Their costs are outside
that comparison. Repeat mode saved **53.1%** versus the median current default total.
File names, timestamps, hashes and test durations can shift these counts.

All ten separate scientific checks passed on all three runs. These are
specific questions about different records. They are excluded from the
routine totals. Each reference contains details that the shorter answer
deliberately leaves in the files. For example, the forecast answer retains
every miss and false alarm of the proposed rule. Use `--full` for all
baseline errors and all 128 assignments.

| Question | Reference | Reference tokens | Returned tokens | Reduction |
|---|---|---:|---:|---:|
| Six matched tests | Audited summary | 1,684 | 783 | 53.5% |
| Harvest substitutions | Paired summary | 2,893 | 752 | 74.0% |
| Billing and spoilage | Challenge summary | 1,640 | 736 | 55.1% |
| Signal delivery | Paired summary | 1,366 | 309 | 77.4% |
| Switching at challenge entry | Outcomes and durations | 946 | 301 | 68.2% |
| Entry score contrasts | 31 history rows | 1,975 | 436 | 77.9% |
| Entry forecast | 128 assignment rows | 8,440 | 384 | 95.5% |
| GPU reference accounting on CPU | Archived controls | 6,536 | 172 | 97.4% |
| Unchanged scientific memory | 33 reviewed records | 3,514 | 52 | 98.5% |
| One historical birth | Full case report | 16,548 | 611 | 96.3% |

The forecast returned **insufficient** despite finding both positives.
The selected birth retained the zero eligible alternate fields. The
archive summary declares five native checks requiring a replay. The
separate host suite passed 18 archived cases, nine cooperative comparisons,
69,629 differential births and a simulated 512-row restart. It did not
exercise a GPU.

The first clean-checkout benchmark stopped at the birth input check
because the ignored native sources had not been prepared. After preparing
the 28 pinned inputs a second run caught the missing previous result in
the short handoff. We restored the paired interaction in the excerpt,
kept the original check and moved input verification ahead of capture.
Both failed attempts are excluded from the three successful measurements.
This is one reason the figures cannot estimate full agent usage.

## Earlier development measurement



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

### Scientific checks during development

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
| 80% less routine input | 93.2% for the final raw-to-brief comparison, 49.3% against the previous tools |
| 90% less repeated context | 91.4% for the unchanged `resume` response alone against the earlier measured command |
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

The previous file glob is alphabetical. Match tasks by name. For the
ten-question scientific check, run
`python3 -BS examples/research/duet/autopilot/prepare.py` first and add
`--birth-root ROOT` to the last command for the prepared historical
replay described in [the guide](README.md). Capturing that comparison
copies the private report, so keep the entire directory private. Omit
`--vocabulary` for byte counts without Node. Inspect report.json, which
includes each response digest in full mode. The handoff and review grow as
science advances. Recheck the scientific questions after each update.
