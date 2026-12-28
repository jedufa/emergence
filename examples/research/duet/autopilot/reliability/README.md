# Local decision journal

Use one dedicated directory per campaign on a local POSIX filesystem. Run the tests from the project root with `python3 -BS -m unittest -v reliability.test_journal`.

```python
from pathlib import Path
from reliability import Journal

design = {"policy": "v1", "engine": "example", "input": "tiny"}
with Journal(Path("demo-ledger"), design, 4) as db:
    screen = db.run("screen", 2, [], "Check two outcomes", lambda: {"hits": 1})
    if screen["hits"]:
        db.run("repeat", 2, ["screen"], "Check two more", lambda: {"hits": 0})
    print(db.keys(), db.used, db.remaining, db.pending(), db.failures())
```

Include the policy, executable and input fingerprints, seeds, and all meaningful settings in the design. Code changes inside callbacks are invisible to the journal. Results and designs require finite JSON data with string keys. Costs and budget are nonnegative integers. The task key, cost, ordered parents and reason are immutable. Parents must already have completed. A cached task returns a fresh decoded object. `db.get(key)` raises `KeyError` on absent or unfinished tasks. Check the exact expected completed key set at campaign end if the policy must account for every recorded task.

- `used` counts completed cost. `remaining` excludes both completed cost and pending reservations. An attempt reserves its cost durably before invoking its callback. Retry with the identical plan to use that reservation. `BudgetExceeded` prevents a new reservation exceeding the budget. This is a budget for distinct tasks. Retries can consume more physical compute. Limit retries and wall time in the coordinator.
- `pending()` lists unfinished keys. `failures()` retains failed and interrupted attempts even after successful retry. Errors record the exception class and at most 1,000 characters of its message. Keep secrets out of error messages. An unfinished start is classified as interrupted during recovery.
- Reopen after interruption and issue the same requests. Jobs may run again if killed before their result commits. Make them idempotent and supervise any child processes separately. A single coordinator serializes writes and may run parallel workers within a callback. Reentrant tasks are rejected.
- Use `readonly=True` to re-evaluate from a completed ledger. No callback runs and no ledger file is written. A missing result raises `AuditMiss` when its plan is admissible. Use `python3 -B` to disable Python bytecode writes. Readers hold shared directory locks. An active writer blocks competing opens with `BlockingIOError`.
- Numbered JSON events form a hash chain anchored to the design and budget. Each event and the head use file sync, same-directory replacement and directory sync. A valid final event beyond the last head is recovered on open. The next writer refreshes the head and discards an interrupted temporary file. The journal detects accidental corruption and missing events. It does not authenticate an untrusted author or detect restoration of an entire older valid ledger.

Tests include a real process kill during a task and simulated interruption between result and head publication. Power loss and network filesystems have not been tested.
