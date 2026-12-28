# Running the scientific supervisor

**Agent calls are off by default.** Each scheduled CPU campaign runs a founder survey, native audit, mechanism study and native audit. Its execution never requires an adviser. The supervisor can also read a completed survey and mechanism study in place. The original [standalone studies](../README.md) keep their existing behavior.

## First run, offline

Use the [autopilot directory](../README.md) on Linux with Python 3.11+, GNU patch and a C++20 compiler. The commands below use the known pilot origin so there is a question to inspect. Choose a different range for prospective exploration.

```sh
python3 -B prepare.py
OUT="$(mktemp -d)"
python3 -BS -m consult run "$OUT" --first 512 --n 1 --index 1 --jobs 2
python3 -BS -m consult status "$OUT"
python3 -BS -m consult audit "$OUT"
```

A queued question consumes no model calls. The supervisor exits when its runnable work finishes. Even a machine with signed-in tools needs an explicit profile to dispatch anything. Status and audit always run offline. Audit rechecks the completed records and reproduces the conclusions. For a fresh simulation replay of the pilot see [the integration test](PILOT.md).

To start with existing data use a new output directory and the original field index. Keep the two source directories available and unchanged.

```sh
python3 -BS -m consult run "$OUT2" --review "$SURVEY" "$MECHANISM" --index 10
```

For a longer study add `--campaigns 4` to the initial run. To extend it, run again with a larger **total** such as `--campaigns 6`. The two additional campaigns use the next unallocated founder ranges and field indices. They retain the original batch size, including when the first campaign came from a review. Indices are unique within this ledger. Coordinate ranges across separate roots and earlier studies yourself. Never count replays and new fields as independent populations.

## Opt in for one invocation

Create a private JSON file outside the repository. Select exactly one trusted profile. No profile is saved as a default and no alternative provider is attempted on failure.

```sh
python3 -BS -m consult run "$OUT" --profile "$PROFILE" --timeout 1800
```

The supervisor dispatches pending questions and any new eligible questions while continuing scheduled studies. A provider can only return a [structured response](../AGENT_CONSULTATION.md). Valid proposals reserve additional work after the baseline. Invalid settings, unavailable tools, refusals, malformed replies, quota errors and expired calls are recorded. An unavailable adviser leaves the queue for a later opt-in. A failed request can close without a plan. Timeouts and quota failures disable further dispatch for that invocation. An active consultation can keep the supervisor open after the last CPU job until its deadline.

### Local model

Use a trusted local-only Ollama-compatible daemon. Only the numeric IPv4 loopback endpoint below is accepted, with a configurable port. Install a local model and replace the example model name. Disable any cloud forwarding in the daemon.

```json
{"provider":"local","model":"my-local-model","url":"http://127.0.0.1:11434/api/generate"}
```

### Signed-in Codex CLI

```json
{"provider":"codex","model":"your-enabled-model","allow_external":true}
```

The operator opts into transmitting the dossier to the selected service. Use a native Codex binary on PATH or specify its absolute path as `binary`. The adapter requires a ChatGPT session in the local CLI credential file and Linux bubblewrap. It rejects API key authentication. It launches an ephemeral read-only session with shell tools disabled, no repository mount, a clean environment and the session file mounted read-only. Sign in or refresh outside the supervisor. The host must restrict provider egress. The process shares host networking. Do not configure this profile on a machine that cannot provide that boundary. The installed CLI must support the flags and JSON dialect tested in [the adapter](broker.py).

### External file bridge

```json
{"provider":"bridge","directory":"/absolute/private/inbox","allow_external":true}
```

Use a dedicated directory owned by the operator with mode 0700. This adapter does not sign in, launch a browser or install a watcher. A separately managed client or human reads `<attempt_id>.request.json` and atomically renames a complete UTF-8 reply to `<attempt_id>.response.json` in the same directory. Check the deadline and ensure the request is still live. Echo the request, attempt and snapshot identifiers. Supply exactly the fields in the request contract. Never run commands from a response. Protect and clean up retained exchange files like the private ledger. If using a signed-in chat session, verify the client correlates final messages to attempts.

The known direct AGY print transport exposes the dossier through process arguments. It is disabled. A trusted external client can use the file exchange if it supplies a private input channel. Unsupported profiles fall back to ordinary CPU work.

## Control and recovery

- Run `python3 -BS -m consult status "$OUT" --after 0 --days 7` for current work, the next question, recent results, budgets and costs. Advance `--after` to the returned cursor to read additional event pages. Token counts are unknown when the transport does not report them.
- Create `$OUT/AGENTS_OFF` to stop dispatch and cancel an active consultation. Already accepted studies continue. Remove the marker and explicitly opt in again to enable new calls.
- Create `$OUT/PAUSE` to drain active work without starting more, or `$OUT/CANCEL` to stop owned work and preserve the journals. Remove the marker before resuming.
- Resume with `python3 -BS -m consult run "$OUT"`. This works offline even when a previous invocation accepted an agent proposal. Keep the same checkout, prepared engine and study settings. A surviving native process holds the writer lock until it exits. Use the same private local POSIX filesystem. Do not run two writers on one root.
- A zero exit means the CPU runs succeeded, even if a consultation failed. Exit 2 can indicate pending work after a pause, cancellation or resource limit. A native failure quarantines the affected branch and blocks its descendants. Independent work continues, and the final exit is nonzero. Inspect the event feed and `logs/`.

The SQLite file `manager.sqlite` stores frozen graphs, evidence, requests, final replies, allocations, failures and claims. Treat it and the data directories as sensitive. Keep them out of source control. The provider receives only a restricted projection. A claim belongs to one target and one cohort. The fixed evaluator tests whether removal prevents survival on both informative fields. It reports exclusions and contradictory cases even if the adviser expected a positive result.

## Limits and scope

| Setting | Default and scope |
| --- | --- |
| `--jobs` | 2 shared CPU study workers, up to 16 |
| `--first`, `--n`, `--index`, `--campaigns` | 7820, 8, 0, 1. Up to 100,000 founder indices and 1,000 field indices in total |
| `--node-seconds`, `--daily-seconds` | 14,400 wall seconds per node and a rolling 86,400 worker-slot seconds per ledger. The scheduler reserves the full limit before launch and settles actual use. Interrupted attempts can retain a conservative charge |
| `--min-free-mb` | Require 256 MiB free before launch |
| `--max-founders`, `--extra-ticks` | 128 additional founders per proposal and 20 million worst-case additional ticks per ledger. Additional tick reservations cannot exceed four times the baseline bound |
| `--timeout` | Up to 1,800 seconds per question including one transient or format retry and any extra reads |
| Consultation capacity | One active consultation and four distinct requests per rolling day per OS account sharing its XDG state directory. Two automatic generations, eight nodes per proposal and three additional evidence handles |
| Size bounds | Initial request up to 16,000 UTF-8 bytes, expanded request up to 32,000 bytes, reply up to 64 KiB. These are byte caps, not token guarantees |

This release supports only the pinned W32 CPU survey and mechanism templates. It cannot change mutation semantics, schedule arbitrary pressures, submit GPU jobs, execute agent code or measure intelligence. See [the design](../AGENT_CONSULTATION.md) for the longer-term research objectives.
