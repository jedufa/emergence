# A scientific autopilot for Duet

Explore W32 memory with fresh random founders, forecast errors, paired interventions and explicit follow-up decisions. This is a bounded CPU research tool. The default workflow uses no LLM, account, network or GPU at runtime. It does not submit jobs to the GPU runner, change selection pressure, or modify the production simulator.

## Optional consultations

The [campaign supervisor](consult/README.md) runs surveys and mechanism tests with automatic audits. Agent calls are off by default. A profile explicitly enables advice for one invocation. Planned CPU work continues through missing credentials, bad proposals, outages and timeouts. See the [design](AGENT_CONSULTATION.md) and [pilot evidence](consult/PILOT.md).

## Run locally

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

## What to look for

* [Origins](prospect/PROTOCOL.md) retain every founding population and both original predictions. A trial can die before the environmental change.
* [Field selection](prospect/PANEL.md) allocates shared alternate food fields to predictions needing a check, plus coverage samples.
* [Timing](temporal/PLAN.md) varies when an older balance is hidden from the scoring computation. [Restoration](recovery/PLAN.md) predicts survival using only pre-restoration observations.
* [Mechanism](mechanism/PLAN.md) tests known and alternative impulse responses. Isolated removal and retention can disagree across environments.
* [Journal](reliability/README.md) records bounded decisions. Retries may require more actual compute. A completed branch is evidence about one counterfactual, never a new founding population.

Public code and calibration only. This exploratory tool adds observation, replay and counterfactual research paths. It makes no inherited claim of GPU compatibility, qualification or production performance.

## Proposed remote research access

[Remote Research Gateway](REMOTE_RESEARCH_GATEWAY.md) and its [OpenAPI draft](remote_gateway.openapi.json) specify an optional, authenticated remote interface to the separate GPU controller and the [consultation supervisor](consult/README.md). They do not enable GPU dispatch, external access or any runtime dependency in this offline CPU tool.
