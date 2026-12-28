# Duet vector4 trial import

This offline adapter reads **one finished trial directory**. It needs Python 3.10+ and the standard library. It validates the case order, checks shared work and returns descriptive endpoint counts for review. It launches nothing, reads no credentials and writes no files.

From the autopilot directory run

```sh
python3 -BS -m ingest "$TRIAL" --diagnostic "$REPORT/diagnostic.json"
python3 -BS -m unittest ingest.test_ingest
```

The Python entry point is `from ingest import import_trial, TrialError`. Call `import_trial(folder, diagnostic=None, plan_sha256=None, output_sha256=None, engineering=False)` with keyword options. It returns a JSON-compatible dictionary or raises `TrialError`. The CLI prints the same summary on success and exits 2 with a short explanation on invalid input. Two optional flags accept independent lowercase SHA-256 digests, `--plan-sha256` for the plan and `--output-sha256` for the CSV.

## What to retain

The source contract is pinned to Emergence commit `01c1711957de80642abbe95d0b4e9f46fb2bb135` under `examples/research/duet/experience/cuda/`. The relevant files are `backend.py`, `reference.cpp`, `genes.hpp`, `overlay.hpp`, `mission.py`, `diagnostics/diagnose.py` and `final/{bench.py,runner.cu,variants.py}`. Keep the original label on the trial directory, such as `full-r0-vector4-2304m`.

| Required file | Contract |
|---|---|
| `cases.txt` | One to 8,192 distinct ordered cases with common horizons. Each line contains seed, mode, law, intervention, field, prefix ticks and challenge ticks. |
| `stdout.txt` | One ordered 43-integer terminal row per case. The first seven fields must equal the case. Both text files use single spaces and LF endings. |
| `results.csv` | Exact header in `ingest.COLUMNS`, followed by the same rows in comma-separated form. |
| `stream.json` | Final runner counter set, including shared development, readbacks, kernel work, weather buffers and device memory. |

**The standard diagnostic return ZIP contains only diagnostic.json.** It has no terminal rows. Preserve the trial directory before deleting a worker. For a transfer, finish the writer first and import a stable local copy. Keep the receipt and expected digests separately. The optional receipt must be complete or screen-only, without pending work, and contain exactly one matching vector4 measurement for this directory name. Its hashes, width, K, cost, budget and stream counters must agree.

Without a receipt or external digests, the check establishes internal consistency only. A matching subset removed from the plan, outputs and counters can evade that check. Other runner variants can share the same layout. Even matching receipts cannot certify a build or prove authenticity. For the exact published 8,192-case mixed plan, the importer also requires the frozen CSV hash from `final/bench.py`. The expected plan digest comes from the first 8,192 `mission.panel(dry=True)` cases at 57,600 + 14,400 ticks. Check `pinned_files`, `diagnostic_status`, `published_full_csv_match` and the horizons before using a summary.

## How to read the summary

- `worlds` counts terminal requests. A root shares seed, growth mode and prefix duration. Its development counters and entry digest must agree across all branches. `work.logical_ticks` charges a prefix per request. `work.executed_ticks` charges it once per root plus every branch’s live challenge ticks and must agree with the stream. Neither count measures elapsed time.
- `coverage` compares each seed and field against the standard 13 cases across all modes. Partial groups can be intentional. The 8,192-case mixed plan ends with two cases after 630 complete groups. Custom plans need no fixed panel size.
- Modes 0, 1 and 2 mean blank, copied and independently signed growth. Law 0 keeps whole inheritance. Laws 1 to 4 mean rare switching, independent row draws, a shared block draw and an inactive-position control. Intervention 0 leaves scoring and marks intact. Codes 1 to 3 withdraw all marks, third-row marks and all other marks, respectively. Code 4 substitutes lag two for lag three in eligible challenge scoring.
- Each nonzero law or intervention requires a control setting **only that axis** to zero. A crossed case can enter two comparisons. Missing matches fail by default. `--engineering` reports their number and suppresses all contrasts. Duplicate worlds fail in both modes, including the runner’s deliberate short forward and reverse checks.
- Within a comparison, `matched` includes early extinctions. The four endpoint cells sum to `live_pairs`, which excludes `prechallenge_extinct`. Survival means final active count above zero. `zero_marker` counts treated rows with zero changed inheritance packets (`changed`), zero removed marks or zero altered score readings, depending on axis and treatment. Those pairs stay in the denominator.
- A repeated direction requires at least two distinct fields of the same seed in the same stratum. A seed with both directions is mixed and can also have repeated support. Shared fields, shared origins, reused controls and benchmark repeats prevent treating counts as independent evidence. Avoid summing across comparisons or treating repeated timing runs as new science.

These rows contain terminal summaries. They cannot resolve event order, variable release durations, restoration, or a mechanism. Mark carriers do not measure exposure to lag three. Screen horizons and engineering panels need explicit review before comparison with full studies.

## Fixture check

With an unmodified local copy of the pinned upstream `archive.json`, run

```sh
python3 -BS -m ingest.check_archive < "$CUDA_DIR/archive.json"
```

The check verifies the file and row digests, then reconstructs the plan and terminal text in memory. All 18 historical CPU rows parsed, with six development roots and one early extinction. Strict matching rejected two intervention cases lacking a same-field control. Removing those two rows solely for a parser test yielded 16 rows and ten live comparisons. Neither subset is a new experiment. No raw fixtures are bundled. The stream and receipt tests use synthetic files. An actual four-file vector4 trial still needs a local end-to-end check.
