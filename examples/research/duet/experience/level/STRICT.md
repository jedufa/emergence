# Level readings under stricter reproduction and local waste transport

This exploratory screen uses only the same four [development origins](README.md) per reading. Training starts with the ordinary W32 policy and zero circuit weights. Each agent supplies one post-action energy reading and a constant one to its three ternary units. No external signs or changes in energy enter the circuit. The native reading is the exact native energy feature, centered adds 12 to that feature, and raw uses integer energy minus 32.

These runs combine four changes relative to the [earlier level experiment](PLAN.md). The minimum energy to mate is 31. Each parent transfers 15 and the newborn receives 30. Jungle effects are symmetric. Waste moves locally with divisor four before each tick, without additional clearance. The native kernel commits reproduction first. We adjust each recorded family before any new energy observation, returning 15 to each identified parent and reducing the child's initial 60 to 30. Native waste turnover continues.

## Original risk schedule

Every stage lasts 2,400 ticks. Native mutation and circuit mutation at 8 per 1,024 remain on throughout training. Risk persists in blocks of eight ticks. All 12 populations survived risks 128 and 224 per 1,024. The step to 288 killed all four centered and all four native sources. Two raw sources survived with 50 and 296 agents. Both died at 320. None reached 384 alive.

Every transfer at 384 therefore used ordinary founders with blank circuits. All died before 7,200 ticks, including with ongoing mutation. With mutation off, intact, bias-only and recurrence-cut trajectories agreed within each origin on all population counters. Independent risk also yielded no survivors. **The main failure occurred before transfer.** The blank-host results do not test what the extinct sources had acquired.

## Additional checkpoints

After seeing this failure we retained the initial 128 and 224 stages and inserted 256 and 272 before 288. Each stage still lasts 2,400 ticks. At the end of each stage from 224 onward, test a fresh recipient for 7,200 ticks at the same risk. All three arms disable new mutations and preserve sexual transmission. Each row describes four origins. Breeder means count children born in the recipient that themselves bred. They include every start and all breeding before extinction.

Triples below are **intact / recurrence cut / bias only**. All three keep the native inputs. Bias only sets the circuit reading to zero, retaining the constant. The cut retains the latest reading.

| Reading | Risk per 1,024 | Sources alive | Recipients alive | Mean breeding children |
| --- | ---: | ---: | --- | --- |
| Centered | 224 | 4 | 4 / 4 / 4 | 16,327 / 21,452 / 16,628 |
| Centered | 256 | 4 | 4 / 4 / 4 | 15,112 / 14,117 / 16,070 |
| Centered | 272 | 4 | 4 / 4 / 4 | 11,472 / 11,851 / 16,000 |
| Centered | 288 | 4 | 4 / 4 / 4 | 10,859 / 11,343 / 16,384 |
| Raw | 224 | 4 | 4 / 4 / 4 | 19,507 / 19,935 / 16,251 |
| Raw | 256 | 3 | 4 / 4 / 4 | 24,619 / 24,670 / 19,038 |
| Raw | 272 | 3 | 4 / 4 / 3 | 26,837 / 26,408 / 14,832 |
| Raw | 288 | 2 | 2 / 2 / 1 | 19,191 / 19,287 / 9,760 |
| Native | 224 | 4 | 4 / 4 / 4 | 17,974 / 18,486 / 17,775 |
| Native | 256 | 2 | 4 / 3 / 4 | 22,731 / 18,963 / 22,274 |
| Native | 272 | 2 | 4 / 3 / 4 | 21,959 / 17,837 / 21,820 |
| Native | 288 | 0 | 1 / 1 / 1 | 13,196 / 13,196 / 13,196 |

Some blank hosts survived in every arm. At 256 and 272 this accounts for one raw and two native recipients per arm. At 288 it accounts for the lone native survival. These cases supply no evidence of inherited responses.

**The extra stages changed acquisition.** The original jump from 224 to 288 killed all centered sources. With the extra 4,800 ticks all four survived through 288. However, at that checkpoint every centered transfer produced more breeding children with the level blinded. The slower schedule changes both training duration and the time sequence of hazards.

**The raw level warrants a closer look.** At 272 each of the three raw transfers with living donors had more breeding children intact than blind. All three survived the recurrence cut. At 288, both raw transfers with living donors again survived the cut. The extra precision of raw energy may be useful even without older state. No reading consistently required both access to the level and recurrent memory in these four starts. This screen does not establish a treatment effect.

## Reproduce

From this directory use Python with NumPy, g++ with C++20 and pytest. Both commands accept only the four development keys. The stricter rules are opt-in. The earlier instrumented development replay produced an identical CSV after the change.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 strict.py /tmp/strict.csv
python3 strict.py /tmp/strict-ramp.csv --ramp
python3 -m pytest -q -o addopts= test_strict.py test_level.py
```
