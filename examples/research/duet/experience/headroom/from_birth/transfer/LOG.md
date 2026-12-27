# Execution record

27 December 2026, CPU only, Linux x86-64, Python 3.12.16 and GCC 14.2.0.
The [original forecast](../forecast/README.md) fixed the behavioral and
depth rules used here. The threshold was selected on that earlier pilot
series. None of those keys enters the new tests.

1. The transfer plan was committed locally before launching. The
   preflight checked 375 earlier archived data CSVs against their
   extraction hashes and 7,983 distinct historical and concurrent
   identifiers, including keys recorded in the current research
   folders. This check missed [one earlier assignment](OVERLAP_PLAN.md)
   recorded in executable source. The identifier count
   can increase as new studies enter the tree. The 64 standard-price
   keys are an intentional subset.
2. Launch with two CPU workers. Each process runs one complete history
   and emits all its development and challenge rows together. Progress
   logs show counts and elapsed time. The outcome tables are not used
   to issue predictions. The original prediction reader stops after
   the 24th mild record. Test fixtures use historical records.
3. During this run we decided to separate the two price periods. The
   [crossover plan](switch/PLAN.md) was fixed before reading any new
   challenge results. A preliminary compilation of the crossover driver
   failed because the name `Probe` was already in use in an included
   header. Renaming that local record to `PriceProbe` made it compile.
   No simulation ran from the failed build.
4. The first executor disconnected during simulation. The last observed
   progress was 63 of 256 cheaper histories. Its temporary files were
   unavailable on recovery. We did not inspect the challenge results
   or issue any forecasts from that incomplete attempt. Its cases
   contribute no extra observations.
5. The replacement executor recovered the published scripts and earlier
   forecast data. All 19 checks of logic and old fixtures passed again.
   At 15:13 UTC the simulation restarted at the original first key.
   The first batch called `panel.group` for the first 64 cheap keys
   with two workers. The scripts used the same compiler, build flags,
   driver digest and case recipe. The preflight had already checked
   every key against the historical archive. The initial local recheck
   during restoration covered a smaller set of 4,589 identifiers.
   A private compressed backup now copies complete files in batches.
   It checks line counts and file integrity without interpreting outcomes.
6. At 15:26 UTC a standard-price worker began in parallel with that
   batch. The initial 64 cheaper histories completed at 15:29. We
   called the original `group` function with resume enabled for the
   remaining cheaper keys, running alongside standard-price cases in
   separate directories. A local concurrency limit around case launches
   let us change the worker count without changing inputs. Both
   queues use the same `run.execute` as the original panel. The
   recheck during restoration covered 6,670 identifiers at launch.
7. For better recovery, we wrote [checkpoints](checkpoints.py) of
   predictions for each complete block of 64 keys before reading
   challenge results. Every block uses the original development
   reader. The previously planned full forecast is still required.
   Its rows must agree byte for byte with the concatenated blocks.
8. Before unblinding, a search of executable schedules outside the
   CSV inventory found that key 3920000071 was also used for an
   earlier fertility experiment. See [the disclosure and sensitivity
   plan](OVERLAP_PLAN.md). All primary tests keep that key. The
   additional checks omit it everywhere and leave the thresholds
   untouched. The audit message now says “assigned starts”.
