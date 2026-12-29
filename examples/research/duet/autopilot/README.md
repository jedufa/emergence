# Emergence Investigator
### A local scientific autopilot for Duet

Run a bounded tree of experiments, keep the controls and let the software decide which histories need closer inspection. The first screen reports changed beliefs, exceptions and competing explanations. An operator or AI can ask for the observation behind each finding, check the selection rule and write a costed review. No model or network is required to run the investigation.

Start with [the product design](design/PRODUCT.md), [what is implemented](design/DELIVERY.md), [the demonstration](blind/PROTOCOL.md) and [the review workflow](desk/README.md). The campaign uses real CPU simulations and frozen, interpretable rules. It operates independently of the GPU deployment. It does not claim general autonomous reasoning or scientific qualification.

CPU and GPU are peer scientific tracks under the [shared research lifecycle](../../../../docs/release/CPU_GPU_RESEARCH_TRACKS.md). This component is the current CPU investigator; GPU work uses its native admitted adapter. Use the common `assist tracks` status report for both.

## Production use and continuous development

The Autopilot is a productive research tool: use it on real campaigns now,
within the supported CPU and GPU routes, and expect continued development over
the coming months. Agents should periodically verify its results against
retained evidence or independent checks, especially when findings are unusual,
consequential or produced by a new capability.

If an agent discovers a defect, fix it, add a relevant regression check, validate
and deploy the correction through the normal safe release workflow, and move on
with the science. Routine defects do not require a separate escalation or lengthy
report. Preserve the original evidence, note material corrections, and flag
anything that invalidates scientific results or compromises safety or privacy.
Production use is not a claim of completed scientific qualification; keep
learning from actual use and improving the Autopilot.

For individual food feedback, use the [CPU lifetime Investigator](lifetime/threshold/README.md)
with `python3 -BS lab.py investigate lifetime --help` in this directory.

## Duet Autopilot 1.0.0 · Investigate a birth

Read the [fresh trial and limits](fieldwork/RESULTS.md) and [what happened to the nine-tick newborn](fieldwork/history/RESULTS.md).

Use the **GitHub source checkout** of the Duet release for this example. In the public autopilot directory, `sha256sum --quiet -c RELEASE.sha256` checks the other files in this component before preparation. The checksum list and repository-wide manifests are synchronized with the consolidated source. For the original 1.0.0 component use its pinned release commit. The separate offline evidence edition uses its own `SHA256SUMS`.

The [birth investigator](inquiry/README.md) follows each survival change into experiments on the child, both parents, allocation order and later interactions. It can pick a particular tick from an extinct branch, intervene at that tick, test the adjacent tick and retry the intervention under new food conditions. It writes its own conclusions, exceptions and open questions. This version applies to the CPU investigation tool only.

On Linux with Python 3.11+, GNU patch and a C++20 g++, run this in the autopilot directory. In a repository checkout run `python3 -B prepare.py` once first. The evidence edition already has the staged CPU sources.

```sh
WORK="$(mktemp -d)"
python3 -B pilot.py start "$WORK" --first 12000 --starts 512 --index 13 --limit 8 --jobs 6
python3 -B pilot.py audit "$WORK" --jobs 6
```

Open `Investigator.html` in the output directory. This is a substantial example. A survey can finish without a single consequential birth. Use `pilot.py status` to see counts during a run and `pilot.py resume` after an interruption. See [the decision rules](inquiry/PROTOCOL.md) and [the intervention definitions](causal_native/README.md).

## Earlier paired campaigns

[Read what the investigator found](blind/RESULTS.md) across 2,048 new founder populations, including a consequential birth with no surviving descendants, a reversal under longer disruption and a forecast tradeoff on a second block. The [ordered machine output](blind/summary.json) keeps the cases and contrary evidence.

## Run the broader paired investigation

Use Linux with a little-endian CPU, Python 3.11+, GNU patch and a C++20 g++. Run in this directory. In a repository checkout run `python3 -B prepare.py` once first. It verifies 28 inputs, copies them under an ignored directory and applies the CPU observation patch only there. The standalone private evidence archive already contains the staged copy and notices. No production engine or GPU path is modified.

```sh
WORK="$(mktemp -d)"
python3 -B campaign.py start "$WORK" --first 4608 --size 1024 --index 5 --jobs 6
python3 -B campaign.py audit "$WORK"
python3 -B -m desk --book "$WORK/review/book.json" inbox
```

The example is substantial. It starts two blocks of 1,024 random founder populations. Every entrant gets two challenge branches. The default ceiling adds up to 994 follow-ups **per block**. The second block uses the next 1,024 consecutive indices and the following field block. The internal labels D and E denote the first and second block of this pair. Preserve the plan to identify which run they came from. Repeating the same indices provides a reproducibility check. To obtain new histories change both start and field block after checking for collisions with prior runs. Repeated recovery fields are intentional.

For a small engineering check, select `--size 4 --extra-cap 0` and an unused start. It may yield only early losses. Use `--until first-survey` to pause. An interrupted or paused campaign continues with `python3 -B campaign.py resume "$WORK" --jobs 6`. View completion counts using `python3 -B campaign.py status "$WORK"`. Status checks presence and an audit checks contents. Keep the working directory on a local disk. Save the original source revision with the evidence.

Open `review/Investigator.html` after completion. The folder also contains Review.md, an inbox brief, the machine-readable book, an independent accounting report and a receipt. A structured decision can be exported from the page. It grants no launch authority. For a single objective choose `python3 -B lab.py run --help` and one of survey, coverage, events, timing or memory. Existing paired missions with the same model lock can be collected without a simulator using `python3 -B campaign.py collect "$WORK"`.

## Keep investigating

Use [the series supervisor](series/README.md) to queue disjoint pairs, reserve a measured tick budget and resume from a timed pause. For any completed mission, [inspect individual founders](origins/README.md), including the histories the attention rules missed.

```sh
python3 -B -m origins "$WORK/D" --list queue-misses
python3 -B -m origins "$WORK/E" --list reference-misses
```

## Read the evidence

- [Entry and forecast rules](prospect/PROTOCOL.md), [field allocation](prospect/PANEL.md) and [discovery by counterexample](mechanism/PLAN.md).
- [Timing](temporal/PLAN.md), [recovery](recovery/PLAN.md), [reversal replication](reversals/PLAN.md) and [event search](hunt/PLAN.md).
- [Automatic feature search](finder/README.md), [observer capacity](stream/README.md), [GPU result import](ingest/README.md) and [restart safeguards](reliability/README.md).

The detector never vetoes a founder. Survey, pulse, field, timing and event branches can share histories. Count founders separately. A surviving endpoint means at least one living agent at 14,400 ticks after the shock. Extinction can stop a branch early. A canceled birth may affect parental energy and later numerical identities, so always read the ID controls.

The public distribution carries reviewed source, calibration and compact examples. Raw private research records and operator logs are excluded. The standalone evidence edition adds the original CPU subset, calibration records, development examples and new raw observations. The source derives from the Emergence W32 research hooks and keeps the original licenses and notices.

## Verify the unattended experiment

From the complete private archive, run the following commands. The first one works without launching a simulation. The second requires Node.js and exercises the local page in a test harness without dispatching work.

```sh
python3 -B proof.py blind
python3 -B -m desk.check_page blind/review
```

For an independent reconstruction from a public checkout, stage the CPU sources as described above, then use an empty output folder.

```sh
REPLICA="$(mktemp -d)"
python3 -B campaign.py start "$REPLICA" --first 2560 --size 1024 --index 3 --extra-cap 994 --jobs 6
python3 -B proof.py "$REPLICA"
```

The comparison expects the published blind/summary.json from the results revision. It audits both missions, checks the frozen detector, and compares per-stage fingerprints of decompressed observations, the full review receipt and the ordered cases. Keep this revision of the code for exact comparisons. A visual change can change the receipt alone. A summary is evidence of recorded behavior, with no assurance of independent replication. To summarize a separate project, run `python3 -B proof.py "$WORK" --write my-summary.json` and compare against that file with `--compare my-summary.json`. The output path must be new.

## Optional consultations

The [campaign supervisor](consult/README.md) runs surveys and mechanism tests with automatic audits. Agent calls are off by default. A profile explicitly enables advice for one invocation. Planned CPU work continues through missing credentials, bad proposals, outages and timeouts. See the [design](AGENT_CONSULTATION.md) and [pilot evidence](consult/PILOT.md).


## Proposed remote research access

[Remote Research Gateway](REMOTE_RESEARCH_GATEWAY.md) and its [OpenAPI draft](remote_gateway.openapi.json) specify an optional, authenticated remote interface to the separate GPU controller and the [consultation supervisor](consult/README.md). They do not enable GPU dispatch, external access or any runtime dependency in this offline CPU tool.

## Standalone CPU studies

From this directory on little-endian Linux, with Python 3.11+, GNU patch, and a C++20 g++ available, choose a new output directory outside the checkout. The small first example tests the workflow. It can produce only early extinctions.

```sh
python3 -B prepare.py
python3 -BS -m unittest discover -s reliability
OUT="$(mktemp -d)"
python3 -B -m prospect.survey "$OUT/samples/demo" --first 7820 --n 8 --jobs 2
python3 -B -m prospect.survey "$OUT/samples/demo" --first 7820 --n 8 --audit
```

Preparation checks and copies 28 repository files, including notices, into an ignored staging directory. The patch adapts the historical CPU observation hooks and command loop in that copy, including the exact earlier version of the shared kernel used for this study. It never writes to the original source paths. The original source and third-party notices apply. If the inputs differ, stop and review the native changes before updating hashes. Use a fresh checkout for a new native version.

A larger example follows. It includes a potentially expensive 512-start survey. Retain the same parameters to resume. The field controller requires at least 16 challenge entrants. The first call stops after 32 matched pairs. The last call buys the remaining 96 for a complete finite benchmark.

```sh
S="$OUT/samples/study"
P="$OUT/panels/study"
python3 -B -m prospect.survey "$S" --first 8192 --n 512 --jobs 4
python3 -B -m prospect.panel "$S" "$P" --index 10 --jobs 4 --stop-after-adaptive
python3 -B -m temporal.study "$S" "$OUT/timing/study" --jobs 4
python3 -B -m mechanism.study "$S" "$OUT/masks/study" --index 10 --jobs 4
python3 -B -m recovery.run "$S" "$OUT/release/study" --locked release/A/rules.json --jobs 4
python3 -B -m prospect.panel "$S" "$P" --index 10 --jobs 4
python3 -B view/build.py --root "$OUT" --out "$OUT/Review.html"
```

Add `--audit` to a completed study command to check its stored observations and decisions. The included A rule is a fitted model for one conditional question. Its generality remains open. The field bench, sampling comparators and private historical regressions require appropriate completed inputs. Raw campaigns, operator state and historical evidence are intentionally outside this source distribution.
