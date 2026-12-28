# Consultation pilot • 28 December 2026

**A live agent proposed one additional CPU study. It falsified a prediction on the selected founder.** A separate outage test finished every planned study without an agent response.

## From observation to new evidence

The original survey at index 512 found a survivor missed by the structural forecast. The mechanism study at field index 1 identified the signature `[1,1,-2,1,-1,1,0]`. Both alternate fields lost survival when the matching output was removed. The supervisor prepared one question offline. A separate agent in the development session read the file bridge request and returned a structured proposal. The pilot constrained it to a single low-cost comparison on the same origin. The agent did not run simulations or see the follow-up outcomes.

The manager allocated field index 2, checked the original survey and ran 16 additional probes. The prediction required a loss of survival on both informative fields. The intact controls survived and removal changed scores in all four comparisons.

| Field | Phase | Intact final population | After removal | After selective retention |
| --- | --- | ---: | ---: | ---: |
| 2710198109 | Initial | 322 | 0 | 458 |
| 2710297150 | Initial | 382 | 0 | 431 |
| 2710396191 | Follow-up | 412 | 344 | 390 |
| 2710495232 | Follow-up | 461 | 0 | 398 |

The surviving 344 contradict the strict prediction. These are four alternate environments for **one** origin, seed 2258686657. The result does not identify a general evolutionary mechanism. The native audit and the supervisor's independent reconstruction of the verdict both passed.

## Failure and restart checks

A separate run reviewed the same audited inputs, scheduled a second one-founder campaign and used an unanswered file bridge with a one-second timeout. The next survey started before the first consultation timed out. Both surveys and both mechanism studies passed their audits. The second founder died at tick 499. The empty mechanism selection contributed zero probes. A subsequent offline invocation added no work.

For a reproducible integration check, [pilot.py](pilot.py) substitutes the recorded decision using a private local test inbox. It runs the original studies, interrupts the new comparison after a real measurement, then resumes without a profile. It checks both report hashes, the single attempt and the contradictory verdict. It needs no credentials or external service. From the autopilot directory, after preparation, run the following.

```sh
python3 -BS -m unittest discover -s consult
python3 -BS -m unittest discover -s reliability
python3 -BS -m consult.pilot "$(mktemp -d)/pilot"
```

The provider tests exercise an isolated substitute CLI, a loopback test server and an actual file exchange. The signed-in Codex service and an installed local model were not exercised. AGY direct print mode is disabled.

## Offline dossier size

A separate replay audited the two historical cohorts and all 226 mechanism probes. It queued three questions per cohort without invoking a model. Raw input counts include each cohort's origins table, mechanism report and probes table once. The request counts sum the stored UTF-8 JSON bodies before delivery, including the response contract and controls.

| Cohort | Founders | Raw input bytes | Queued request bytes |
| --- | ---: | ---: | ---: |
| A | 512 | 131,723 | 14,778 |
| B | 1,024 | 238,307 | 14,719 |
| Total | 1,536 | 370,030 | 29,497 |

The smaller payload is useful for review. Actual tokens depend on model, retries and extra reads. These checks do not measure scientific gain over a matched unassisted campaign, or qualify a provider for unattended operation.
