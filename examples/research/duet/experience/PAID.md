# The price of memory and the cost of easy reproduction

Continue with [How memory evolved](OPPORTUNITY.md) for a replay from
independent random policies, a survival forecast and a separate test
of the cost of longer memory.

27 December 2026 · W32 CPU experiments · base f7a9e6b · follows
[Growing memory](GROWING.md).

**Easier mating produced more births in 96 of 96 new pairs. All 192
worlds contained 512 agents when conditions worsened. Just 9 of 96
easy-mating populations survived, against 34 of 96 at the usual
threshold.** The extra 1,399,861 births exactly balanced the extra
deaths. A count of babies can describe turnover while telling us little
about a population's ability to survive a change.

There is a second constraint. A blank memory unit can cost energy for
many generations before mutations connect it to anything useful.
In a separate replication, 17/64 worlds survived after sharing the
cost early, against 1/64 paying individually throughout. Every agent
paid for its own units later. Removing access to just the third reading
in the challenge erased every survival in that comparison.

These two results concern prepared foragers in specified environments.
[Testing both changes together](joint/RESULTS.md) did **not** establish
one best combination. Costs, capacity and partner access remain part of
the science. A rare success in a designed ecology does not explain every
failure in the original project.

## One world from the beginning

Use a little-endian Linux CPU, Python 3.10+ and a C++20 g++. From the
repository root, the default command below rebuilds and runs one history.
No archived agents, GPU, third-party packages, network or intermediate
selection. Temporary compiles use the serial form of the W32 kernel.

```bash
e=examples/research/duet/experience
python3 "$e/native_return/survivor.py"
```

Seed **3356398932** starts with the native founder bytes and no additional
loci. Mutation adds, connects and removes units. The same population
faces ordinary timing, two interleaved food histories, then ordinary
timing again. At 216,000 it has 512 living agents after 597,747 births.
The command checks 84 measurements, 168 standardized test rows and
85 records of states and intervening lifecycle events. The [full
record](native_return/RESULTS.md) includes the paid failure selected
before the extension, all four earlier survivors, the unaltered timing
controls and an alternate implementation.

The original W32 mutation operator cannot add these cells. The CPU
experiment adds that ability, an energy reading and a designed ecology.
In this native-row replay it also reduces the constant input from 32 to
1 from the first decision. The history is uninterrupted. It cannot
reproduce the old CUDA experiment under unchanged rules. There is still
a ceiling of six units here. Genes pass between generations. Working
state starts afresh. We found neither open-ended growth nor evidence of
one individual learning across changes.

Three other histories illustrate different evidence.

| Reproduce from the root using the variable above | What it shows |
| --- | --- |
| [python3 "$e/cycles/replay.py"](cycles/RESULTS.md) | Prepared seed 3850093767. Only 1 of 48 histories met the strict change-and-return criterion both locally and with standardized inputs. The panel missed its joint test. |
| [python3 "$e/thrift/replay.py"](thrift/README.md) | One expensive surviving history for 230,400 ticks. Two connections made a difference to the choice of agent 204139 at tick 68,407. |
| [python3 "$e/return_path/replay.py"](return_path/RESULTS.md) | The sole survivor in 512 nearby random-policy starts. One reversal followed by extinction on return, even after extending the time. |

The native-row survivor depended on the earlier reading during the
middle challenge but still preferred the recent harvest on standardized
opposite sequences. Varying the earlier outcome while the last balance
stayed flat moved gathering by 73.4 points, versus 20.3 averaged over a
gain and loss. This follow-up was chosen after seeing the discrepancy.
The twice-switching population in the table is a **different** case.

## Work plan and record of decisions

Each row links the protocol or its report, which links the detailed
protocols. Short hashes identify decision points in this branch.
Follow-ups based on inspected outcomes are kept separate from new tests.

| Question and order of work | Observations and decision |
| --- | --- |
| 1. [Choose a mutation before the future is known](prospective/README.md), ad4d427 | Preventing the first qualifying edit reversed survival in 14/32. Nine changes favored keeping the edit and five favored blocking it. No consistent direction passed. Follow one childless carrier. |
| 2. [Remove the visible clock](aperiodic/README.md), b080c9f | 3/32 masked and 2/32 visible survived. None of seven tests passed. Change which prior outcome predicts food and test decisions with both sequences ending at equal energy. |
| 3. [Charge even blank storage](upkeep/RESULTS.md), df673fb | At high personal cost, 28/48 built a path spanning three readings. One retained any such path by the shock. Both personal prices failed the full usefulness test. [Charging only connected units](dormant/RESULTS.md) improved retention but left one survivor. |
| 4. [Change the payer partway](carry/RESULTS.md), cac1716, then 26766cd | The initial 19/48 versus 5/48 weakened after excluding four inspected origins. Fix a fresh panel. All six planned comparisons passed, including survival at 72,000 and 115,200. |
| 5. [Change the informative harvest](aperiodic/CROSSOVER_RESULTS.md), 8d2b48f, 163f46b | 29/32 shifted preference in the predicted direction. The corresponding survival result missed. In [one selected pair](aperiodic/TRANSFER_RESULTS.md) preference moved with exchanged chromosomes. [Partial exchanges](aperiodic/PARTS_RESULTS.md) were less consistent. |
| 6. [Test a pre-shock flag](aperiodic/DURATION_RESULTS.md), 52c4777 | At a signed response of at least 0.25, 4/6 flagged and 0/34 other new origins survived. The duration claim failed. Further cohorts contain both missed survivors and false alarms. |
| 7. [Remove the prepared action](random_pair/RESULTS.md), 6f7864c, 7c70ed7 | Keeping compatible random policies adjacent helped a second generation establish. Only one direct near history cleared the shock. Changing early costs did not make success common. |
| 8. [Follow the costly case](microscope/README.md) and [the random family](return_path/RESULTS.md), 8bc74e8, 9739972 | A private change from 41,47,47 to 55,47,47 switched gather to rest. A separate family descended entirely from two founders and failed the return. |
| 9. [Test two changes on new starts](cycles/RESULTS.md), d2f93ee | The two paired changes and the initial difference passed. The second and third endpoint comparisons did not. The rare strict pass repeats in isolation. |
| 10. [Raise the threshold to become a parent](fertility/RESULTS.md), 348950f, 5e00f2d, 148c1c0, 6c5d4d6 | Threshold 90 was unreachable before reproduction. Preserve the mistake. Test reachable 65 and 66 separately. The initial 40 vs 60 survival result failed. Use 96 new pairs. All three new tests passed. |
| 11. [Continue every native-row survivor](native_return/RESULTS.md), fdf0515, 373e452, cc52e1f | All four lived through the ordinary continuation at both prices. Only one free history survived the changed timing. No paid history did. Test dependence separately from preference. |
| 12. [Trace the childless carrier](prospective/CHILDLESS.md), [delay the displaced birth](prospective/vacancy_results.md), a2ad37f | Restoring its five actions rescued the measured trajectory. Reserving one slot delayed extinction by 175 ticks and did not rescue it. Slot order alone did not explain the outcome. |
| 13. [Cross payment with mating](joint/RESULTS.md), 84b27cb | New 40-seed panel. Personal 40, personal 60, shared 40 and shared 60 yielded 0, 4, 8 and 10 survivors. Early sharing helped at 40. Two extra survivors at shared 60 did not establish superiority over shared 40. |

## Scale of the three most recent prospective panels

| Fresh observations only | Seeds | Intact worlds | Ticks elapsed | Agent decisions | Births |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mating replication | 96 | 192 | 11,809,263 | 5,749,706,045 | 36,602,440 |
| Payment replication | 64 | 128 | 8,496,948 | 3,972,919,474 | 25,192,180 |
| Four-way comparison | 40 | 160 | 10,538,657 | 5,112,096,165 | 32,578,923 |
| Total work in these panels | 200 | 480 | 30,844,868 | 14,834,721,684 | 94,373,543 |

These counts sum only source and intact challenge windows, including
the longer follow-up where specified. No restriction copies, replays,
earlier panels or missed ticks after death enter them. The 200 seeds
are disjoint across the three designs. Pooling the outcomes for a
single significance test would combine different questions.

## How to audit this

For paired contrasts the unit is one seed. An observation per agent,
another tick, a sibling, a future map or a repeated endpoint is not an
independent origin. Deaths stay in the denominators. Each protocol sets
its own family of comparisons, directions and corrections. No correction
covers this entire exploratory program. Scores on hypothetical histories
measure decisions, not accuracy in predicting actual food. An inherited
path need not change an action. Survival of an intact branch and loss
under a restriction show dependence in these conditions, without
isolating every later consequence of the changed decisions.

[PAID_MEASUREMENTS.json](PAID_MEASUREMENTS.json) records SHA-256 digests of
the evidence bundle's data directory. [verify_paid.py](verify_paid.py)
checks those digests, regenerates derived tables, reconciles the
recorded histories and rebuilds the viewer. Leave the HTML beside
the data directory to check its bytes too. The full bundle includes
the source, plans, counts, development evidence, test logs and Git IDs.
The simulations themselves do not need the evidence archive.

```bash
python3 "$e/verify_paid.py" /path/to/extracted/data
mkdir mating-fresh
python3 "$e/fertility/run.py" mating-fresh/panel.csv --fresh --jobs 6
python3 "$e/fertility/analyze.py" mating-fresh mating-fresh/res --fresh
python3 "$e/carry_fresh/run.py" payments.csv --jobs 6
python3 "$e/carry_fresh/analyze.py" payments.csv payments-results
python3 "$e/joint/run.py" joint.csv --jobs 6
python3 "$e/joint/analyze.py" joint.csv joint-results
```

## Engineering checks and limits

We used g++ 14.2.0 with C++20 and Python 3.12.16 for the CPU
experiments. The combined test run exposed two module-name collisions
during collection. Relay and sparse now import their specific study
modules. The longer ledger supports 85 boundaries while keeping the
earlier 29-boundary default. A truncated-tape test exposed a diagnostic
ordering problem. The reader now checks the tape length before indexing
the associated observation. The combined analysis tests cover paired
directions, a changed window, duplicate input and a partial history.

The alternative debit implementation reproduced all 7,680 windows of
the 160 four-way histories, including restrictions and scheduled empty
tails. All 177 measurement and summary files across 17 directories
passed the combined check. A clean export also reproduced all four
individual histories above, including the selected extinction.

The focused suite passed 197 tests and 19 subtests with one third-party
pytest deprecation warning. The separate 20-test analysis run overlaps
this suite and does not increase that count.

The representative CPU gate under Python 3.14.11 passed 398 tests.
One test skipped for missing raw campaign outputs, two historical
sentinels were deselected and three expected failures need a native
ACS artifact absent here. The first 3.14 run had four interpreter
discovery failures. Setting EMERGENCE_PYTHON to the same executable
for subprocesses corrected them. The 3.12 environment alone lacks
the gate's compression.zstd dependency. No CUDA parity or GPU timing
claim follows from these checks.

To repeat from the repository root in an environment with the test
dependencies installed, use the appropriate interpreter for each suite.

```bash
PYTHONPATH="$PWD" python3 -B -m pytest -q -o addopts= examples/research/duet/experience
EMERGENCE_PYTHON="$(command -v python3.14)" python3.14 -B tools/release/validate_cpu.py
python3 tools/release/privacy_guard.py --working-tree-only
```

## Next work, in order

1. **Separate turnover from opportunity.** Keep the same W32 geometry,
   256 prepared founders, free storage and 40 versus 60 contrast. Vary a
   logical occupancy limit below the physical 512 slots and independently
   vary the eligible local partner set. Record attempted unions, eligible
   pairs, rejected births by cause, parental reserves, vacant time, adult
   deaths and offspring that later reproduce. Test for unchanged behavior
   and identical event digests when the limits are inactive. New limits
   must preserve energy accounting and deterministic proposal order.
2. **Test a prediction before selection.** Freeze new seeds and comparison
   families before seeing outcomes. Keep every origin. Compare the 0.25
   flag with late food return and turnover on the same living sources.
   Inspect unflagged survivors and flagged failures. Never stop or breed
   a world based on a private test.
3. **Return to random policies.** Test the best-supported ecological
   contrast with no prepared gathering action. Keep establishment and
   conditional survival separate, then report survival over all starts.
   Do not select founders by access to the eventual test.
4. **Only then vary capacity and hardware.** Test larger ceilings with
   matched mutation opportunities and prices, including a common task
   that benefits from remembering farther back. Establish actual use with
   single-reading changes and independent replay. Port a useful panel
   to CUDA with CPU spot checks before scaling it up.

The [separate GPU week](../../week/README.md) measures a supplied warning
cell. Its existing results are useful for that question. A longer run
cannot test the growth or mating mechanisms here. This series did not
change its kernel, launch configuration or ongoing run.
