# An unattended series

A local supervisor runs one paired investigation at a time. Each pair gets a separate review, two consecutive founder blocks, two field blocks and its own locked detector. A later pair never sees earlier scores. The series stops at the last authorized pair or at a failed comparison. The operator can inspect all results before deciding on a new question.

For example, the following commands plan four very small pairs using 32 starts in total. They are a workflow check with all investigation stages beyond the base comparison disabled. Choose a new directory and check that the range and field blocks are unused before a scientific run.

```sh
WORK="$(mktemp -d)"
python3 -B -m series plan "$WORK" --first 8000 --size 4 --pairs 4 --index 30 --extra-cap 0
python3 -B -m series run "$WORK" --jobs 4 --seconds 60
python3 -B -m series status "$WORK"
python3 -B -m series run "$WORK" --jobs 4
python3 -B -m series audit "$WORK"
```

For the full local memory investigation, set a suitable size and leave the default extra cap of 994 arms per block. A pair of 1,024-start blocks reserves at most 205,574,400 measured world ticks. The formula is twice the sum of 57,600 times block size and 14,400 times the sum of twice block size and the extra cap. The plan includes every founder and the full cost of every potential control, including the withheld grid. With `--max-ticks`, the planner refuses a series that could exceed that bound. The limit covers logical measured ticks only. A replay, compilation, retry, reconstruction, review and audit also consume physical resources.

- The run command starts or continues the fixed series. Use `--batch 1` to complete at most one more pair. Use `--seconds N` to interrupt a running campaign process group after a time allowance per invocation. Inspect `complete` in the output. A timed pause leaves a pending reservation and returns successfully. Cleanup and checking receipts can take extra time.
- The journal holds a local lock, reserves the full pair before starting and retains interruptions. Completed pairs consume their ceiling even when worlds die early. Pending and completed tick ceilings plus free ticks add up to the plan's maximum. The actual recorded count appears separately. A failed operation requires explicit resume with the same plan and software.
- `status` reports file presence only. Resume checks the saved review and will refuse changes. Audit rechecks every raw mission, detector, ranked question and receipt without dispatching simulations. The final index points to each pair's review by directory and revision. Open `pair-0001/review/Investigator.html` or use the desk CLI with its sibling `book.json`.
- Use a local POSIX filesystem and a trusted source tree. Separate series do not coordinate allocations. An external kill of the supervisor can leave a worker running until it finishes. Its campaign directory stays locked while active. Unexpected partial data should be preserved for diagnosis. This is a finite local queue, with no cluster, network, GPU allocation, billing or agent service attached.
