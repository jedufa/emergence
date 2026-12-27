# Execution record

27 December 2026, CPU only, Linux x86-64, Python 3.12.16 and GCC 14.2.0.
The [original forecast](../forecast/README.md) fixed the behavioral and
depth rules used here. The threshold was selected on that earlier pilot
series. None of those keys enters the new tests.

1. The transfer plan was committed locally before launching. The
   preflight checked 375 earlier archived data CSVs against their
   extraction hashes and 7,983 distinct historical and concurrent
   identifiers, including keys recorded in the current research
   folders. No collision with the 256 new keys. The identifier count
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
