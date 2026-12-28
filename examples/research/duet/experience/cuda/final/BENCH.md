# Duet GPU benchmark

Use the isolated experiment checkout on the campaign PC. Leave the production checkout, records and service alone. Run these commands from the repository root with the GTX 1660 Ti idle. The successful earlier toolchain was CUDA 12.4 with GCC 13.

```bash
d=examples/research/duet/experience/cuda
export CXX=g++-13
: "${DUET_CAMPAIGN_ROOT:?Set the verified production directory}"
python3 -BS "$d/final/test_bench.py"
python3 -BS "$d/final/review/test_scorecard.py"
work=$(mktemp -d "$HOME/duet-final-XXXXXXXX")
python3 -BS "$d/final/bench.py" --out "$work/results" --fresh-baseline --confirm --profile
python3 -BS "$d/final/review/scorecard.py" "$work/results/diagnostic_return.zip" > "$work/SCORECARD.md"
```

Set `DUET_CAMPAIGN_ROOT` or supply `--campaign-root` with the production directory before GPU testing. The benchmark searches for `status.json` there and in its `run` subdirectory. GPU runs require paused or complete status. The benchmark checks the user service, compute processes, temperature and memory. It stops on a failed check or an invalid result. Preserve the folder on any failure. A new invocation needs a fresh output directory. There is no automatic retry at reduced size.

## What runs

1. Build the frozen baseline, the previously measured `stream/all` configuration and the selected experimental binaries. Verify the baseline and stream source inventory against the earlier results. Record source and binary hashes, compiler versions, flags and resource reports.
2. Compare each binary to the frozen GPU runner on a short K=1 control spanning the tick-2400 rule change, two different challenge fields and a duplicate case. Reverse the order at K=64 with a 3 MiB cap to force multiple small pools. Check all 18 archived rows at K=32.
3. Alternate the order of timed configurations across two rounds for each panel. Use K=64 and compare every timed CSV against the first `all` run for its panel. Check input order, integer bounds, all 43 columns, entry and terminal fingerprints, work counters and memory accounting.
4. Screen 1,638 cases drawn from the 126 origins with survivors in each of three recorded historical conditions. Run 16,384 development and 1,024 challenge ticks at a 768 MiB explicit cap. This enriched sample is intended to expose costs in populated worlds. See `physical_mean_dev_agents` for the density observed in each run.
5. For both the fastest new candidate in that screen and the measured `all` reference, compare 384, 768, 1,536 and 2,304 MiB caps on 8,192 rehearsal cases with 8,192 + 2,048 ticks. The cap changes pool capacity. The GPU limits on active blocks and warps within each SM also depend on kernel resources.
6. Retest the two fastest new candidates and `all` at 768 MiB, plus the best cap for each of the two capacity tests. Measure `all` at the candidate’s cap too. Compare these configurations on the same 8,192 rehearsal cases at 57,600 + 14,400 ticks. Check each full CSV against SHA-256 `d7e50b38945334493b38a566a4b4ef49b6c47cee2e055d24ab73ee1f3b2abeb9` from the earlier frozen baseline. The winner is the lowest median wall time including startup, transfers and reporting. The established `all` runner can win.
7. With `--confirm`, the full comparison also includes the dense leader from each predicted development block count. The test queries the runtime on this GPU after compilation. The fastest new full configuration and the best full `all` cap are fixed before confirmation. Run 630 other rehearsal origins, 8,190 rows at full horizon. Compare to `all` at 768 MiB, the matched cap and the tuned reference cap. Duplicate configurations run once per round. Each holdout output must match its own `all` reference. This panel has no historical CSV pin.
8. With `--profile`, run Nsight separately from timing. Use the same dense panel. Target one matching development launch after skipping 192 matching K=64 launches and the first matching challenge launch for `all` and the strongest new runner. Also request development profiles for the residency leaders and the two original four-block experiments. Missing counter permissions or a missing profiler are recorded. A profiler wrapper may suppress the separate stream statistics file. In that case the output CSV must still match and the profile records the pool count as unverified. Every timed comparison requires full accounting.

## Options

- `--build-only sm_75` compiles the suite without GPU access or campaign checks.
- `--screen-only` ends after the capacity comparison. Its result has no full-run winner.
- `--fresh-baseline` adds a new frozen baseline in every full round. Use it for a contemporaneous speedup claim against the original. The previous two baseline runs took about 17 minutes in total.
- `--variants NAME ...` selects new runners. Use `--help` for choices. Baseline controls and timed `all` comparisons are always included for GPU runs.
- `--finalists N` changes the number of new candidates retested at the full horizon. `--repeats 4` increases precision when candidates are close. `--budgets 768 1536` changes the capacity test and always retains 768 MiB.
- `--device N` selects a physical device subject to inherited visibility. The default per-child timeout is 1,200 seconds.

## Reading the result

Return `$work/results/diagnostic_return.zip`. The Markdown scorecard is a local review aid. It recomputes paired ratios from recorded times, checks the output identities and reports missing profiler data. It contains the incremental `diagnostic.json` report. The output directory also retains plans, complete rows, compiler logs and binaries, command records, stderr and device samples. If a failure interrupts testing, the last pending label identifies the attempt. Training or simulation on the CPU is never part of this script.

The `comparisons.full` table records paired wall-time ratios against `all`, each sample, median seconds, throughput rates and explicit bytes. `paired_vs_baseline` appears when a fresh full baseline ran. Two samples can reveal a large effect, but small differences may come from clocks, sampling overhead or load. Inspect both rounds before deciding. GPU times under `measurements[].stream` exclude setup, result transfer and most host work.

- `executed_tps` counts physical ticks once for each executed development root and every live challenge.
- `logical_tps` counts completed ticks for every requested row, including shared prefixes.
- `physical_dev_tps` and `physical_challenge_tps` use the respective CUDA event times. `physical_mean_dev_agents` weights each shared development once. The older `mean_development_agents` uses row weighting.
- `peak_explicit_bytes` covers the model buffers, mappings, packets and scratch. Device memory samples also include the runtime, display and other device allocations. Sampling can miss peaks.

The assessment concerns the best new full configuration, even if `all` wins. `faster_every_pair` checks all full and holdout pairs against the 768 MiB, tuned and same-cap controls. `full_10x_every_pair` checks all fresh full baseline comparisons for that candidate. A null value means no fresh baseline ran. These tests are descriptive. Two repetitions and a held-out input panel cannot prove stability or statistical significance.

This benchmark uses engineering panels and historical fixtures. Its results cannot be appended to production.
