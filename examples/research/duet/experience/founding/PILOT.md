# Development screen for first-generation foraging

This screen reused only four earlier eligibility pairs, source 1050000013 + 2111i and host 1060000019 + 2179i for i from 0 to 3. It informed the [prospective plan](PLAN.md). All source exposure probabilities below are per 1,024. The original source reserves are high unless stated otherwise. The fresh host always faces risk 384 and eligibility 60.

## Initial policy and reserves

At constant risk 224, all four sources with eligibility 31 lived through 14,400 ticks and all four intact frozen transfers lived through 7,200 ticks. This held with starting gather cutoffs 32 and 64.

| Source condition at eligibility 60 | Direct children | Reached 60 | First payments | Sources alive at 2,400 | At 4,800 | At 14,400 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cutoff 32 | 1,179 | 1 | 0 | 0 | 0 | 0 |
| Cutoff 64 | 1,461 | 1,027 | 549 | 4 | 0 | 0 |
| Cutoff 32, founders at 30 | 0 | 0 | 0 | 0 | 0 | 0 |
| Cutoff 64, founders at 30 | 452 | 315 | 220 | 3 | 0 | 0 |
| Cutoff 32, both mutations off | 1,176 | 0 | 0 | 0 | 0 | 0 |
| Cutoff 64, both mutations off | 1,465 | 1,039 | 537 | 4 | 4 | 0 |

Direct children are born to two original founders. The counts pool their outcomes across these four sources. They are nested within their source histories. Neither higher cutoff nor initial reserves guaranteed long-term survival. With both mutation processes off the observed maximum balance of a direct child before paying at cutoff 32 was 34. With mutation one reached 66. Raising the initial cutoff made the next generation much more likely to breed. They still died out in the moderate environment.

## Other variants and selection

We tried cutoffs 56, 72 and 88. None of those sources survived at 14,400. The full list including low-reserve cases is the core set in [pilot.py](pilot.py). At cutoff 64 varying the starting gather slope while preserving the balance cutoff produced one surviving source and transfer out of four at slope 4. None of the eight other alternative slopes produced survivors. Changing only the circuit mutation rate to 1, 2, 4, 16, 32 or 64 gave no surviving source.

Lowering source risk while holding the stricter economics fixed helped. Risks 96 and 128 each yielded four surviving sources and two successful intact transfers with mutation off. At 160 two sources survived and no intact transfers did. At 192 and 208 all sources died. A follow-up tried eight fixed and rising schedules at each starting reserve. Risk 144 gave three surviving intact transfers with native reserves and one with reduced reserves. At constant 128, all eight sources lived across the two reserve conditions and two transfers succeeded within each. We chose 128 because it was a simple stationary case with some success even after removing the initial reserve advantage. It is an exploratory choice. No claim follows about which schedule is best.

## Reproduce

From this directory with a C++20 compiler, Python and NumPy, use new output names in an existing directory.

```bash
python3 pilot.py /tmp/founding-core.csv --set core
python3 pilot.py /tmp/founding-extra.csv --set extra
python3 pilot.py /tmp/founding-rescue.csv --set rescue
python3 compare.py /tmp/founding-dev.csv --development
```

The first three scripts print survivor counts in the six source windows followed by the two windows per host arm. The extra and rescue sets include some repeated settings. The observer adds first-payment diagnostics. The core runs reproduced all 896 original stage records without the observer. The development command repeats only the eight selected treatments on the old keys.
