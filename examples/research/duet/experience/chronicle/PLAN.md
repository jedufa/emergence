# Deterministic replay of the uninterrupted episode

This is a retrospective software check on the [completed study](../memory/UNBROKEN.md). It adds zero independent worlds. We already know that origin 1 survives and origin 0 fails. These are the first success and first failure in archive order. Both are selected illustrations. Development used the old seed 1050000013.

## Locked procedure

Use all 96 published seeds in the original order, with the original 256 founders, no state import and no change of world. Each origin runs once from tick 0 through at most 72,000. Run the same 24 source windows of 2,400 ticks, immediately followed by four high-risk windows of 3,600. Preserve the source clock, population, physiology, site fields, family links and all controller state across the risk increase. Only measurement counters and cohort flags restart at a window boundary. Stop advancing on extinction, retaining the remaining empty rows.

Compile the C++20 serial execution path with g++ at -O3 and assertions enabled. Use a single observer call at the end of the completed tick in a private temporary copy of the memory loop. Verify every field of every one of the 2,688 source and hard records against the corresponding rows of the original unbroken.csv. The original file is pinned in [audit.py](audit.py). The [origin manifest](origins.csv) records the seed and SHA-256 of those 28 headerless LF-terminated records for each origin. The original publication did not record binary states or all events.

Independently launch new processes from a second g++ build at -O2 with automatic variables initialized to a pattern on indices 0 through 7. Require exact equality of rows, first-event records, full tape hashes and all hashes at founding and 28 boundaries. Audit the event stream for order, legal births and deaths, identity, live slots and consistency with every boundary. No seed substitutions or exclusions. Any mismatch fails the check. A technical retry must preserve the code, seeds and schedule.

## Descriptive firsts

Record the first birth, first effective circuit mutation, first birth carrying a structural difference, first such birth with a positive gather-minus-rest contribution after a unit gain, and first parent carrying a difference. Follow native event order with the lower-UID parent checked first. These are population firsts. They imply neither survival of a lineage nor a causal route to eventual success.

In each risk period, record the first action for which a gather choice differs when the earlier energy is replaced by the current one for scoring. Require an actual previous nonempty harvest with magnitude above one, a surviving comparison carrier, two completed readings in that period and both energies in 1 to 1,023. Break same-tick ties by slot. Reconstruct the native site update on a scratch copy, check the actual action against the engine, and discard the alternative. No alternate history advances and nothing from this observation is fed back. This is a one-decision illustration, separate from the original multi-generation intervention. There are no new statistical endpoints.

## Execution

From the repository root, use a fresh output directory name. The first command runs all episodes. The second checks saved tables without simulation.

```bash
p=examples/research/duet/experience/chronicle
python3 "$p/audit.py" unbroken.csv checked --jobs 2
python3 "$p/audit.py" unbroken.csv checked --check
python3 -m pytest -q "$p/test_chronicle.py"
```

All additional state and event digests are computed by this replay. After verification the compact checks.csv will be published as proofs.csv. Raw transient binary tapes stay local.
