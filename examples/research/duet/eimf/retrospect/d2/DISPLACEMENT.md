# One lost birth and the first changed choice in a grandchild

In the recorded D2 pool 7000984, newborn 151943 acquired the [tracker
rule](README.md) at tick 50,427. The next newborn, 151944, immediately
displaced it in slot 12. It never acted. Everything below about its offspring
comes from alternate histories.

Reproduce this selected case with Python 3.10+ and a C++17 compiler named
`c++`, from the repository root.

```sh
python3 -BS -m examples.research.duet.eimf retrospect fork
python3 -BS -m unittest examples.research.duet.eimf.retrospect.d2.test_fork
```

## What changed

The [reader](fork.py) starts each colony with the same seeds and laws.

1. Preserve the recorded displacement.
2. Consume the same full-pool random draw and redirect only newborn 151944
   to slot 140. This spares 151943 and removes resident 151013.
3. Use the same redirect and give 151943 its parent 151643's decision table.
   The only changed genetic site at birth is bit 53.
4. Repeat each spared history with one post-pause state exchanged in the
   grandchild. These controls stop at the first differing action.

Slot 140 was selected after examining alternative destinations in earlier
work. This command reruns only the recorded destination and that one
alternative. It does not estimate a rescue probability. Comparing the two
spared histories holds the placement change fixed. Comparing the recorded
and spared histories also changes which other resident survives.

## The local effect

In both spared histories the entrant lived 144 decision ticks, produced three
children by 128 ticks and four overall, then was displaced at tick 50,571.
Child 152271 was born at 50,524 and its child 152446 at 50,570. The first
observed choice difference was in that grandchild, in slot 133.

- At 50,593 both copies encountered a blank in state 3 with energy 66.
  The switching table stayed in 3. The parent table moved to 1. In the
  source encoding, state 3 and a blank select entry 10. Its loss update reads
  bits 52 and 53. Bit 53 alone distinguishes destinations 1 and 3.
- Both copies chose alike on the next four food offers. On the next blank,
  at 50,598, the switching table again stayed in 3. The parent table moved
  from 1 to 2.
- At 50,599 each had energy 74. B was offered and A was profitable.
  Refusal on the switching table cost one. Gathering on the parent table
  cost ten. They ended at 73 and 64 energy and both entered state 3.

Each state-exchange control changes only 152446's post-blank state at
50,593. The switching genome then makes the costly choice and the parent
genome avoids it. Through 50,599 each intervention reproduces the choices
of its opposite unaltered history. The rescued parent copy ends in state 1
while the unedited switching copy ends in 3. Equal actions can conceal
different internal states.

## Later population

At tick 65,536 each complete population held 256 living individuals. In the
recorded history the entrant left no kin and there were no exact trackers.
In the redirected switching history all 256 descended from the entrant.
Of these, 124 matched the rule on unbroken lines of matching ancestors.
In the redirected parent-copy history the entrant left no surviving kin.
Two unrelated exact trackers remained.

The state swaps identify the local nine-unit difference. They stop before
the later census. Subsequent competition, births and placement can reassign
random draws to different individuals. The experiment leaves open how much
the first choice contributed to later family survival.

## Verification

The pinned [capture driver](fixtures/capture.cpp) and [classifier](fixtures/source.hpp)
come from `selection` under the same archive revision and shifts directory as
[the simulator and three census lines](README.md). The reader verifies inputs
before compiling in a temporary directory. Raw replay data stay in memory.

- The original capture driver must reproduce the archived rows at 4,096,
  16,384 and 65,536 byte for byte. Its instrumented historical arm must reproduce
  the full capture output. All five runs check the same incoming and displaced
  serials, alternative resident and the next values of all six random streams
  on copied engines at the fork.
- The three full trajectories sample elapsed ticks 0, 1, every positive
  multiple of 128 and the cutoff, giving 121 records each. Kin include the
  focal individual while alive. Continuous carriers require a matching
  ancestor chain through the focal birth. Removal 0 means still living,
  1 energy death and 2 displacement.
- Each of the four spared runs supplies 44,030 decisions from tick 50,428
  through 50,599. Python independently reconstructs actions, energy changes
  and state updates. It aligns tick, slot, serial, parent, birth time, paying
  sign, regime, incoming energy, cue and gap flag. Only the last choice by
  152446 differs between the two runs without state intervention.
- In-memory CSV serialization must reproduce both original SHA-256 digests,
  for 363 trajectory samples and the grandchild's final seven updates in
  each of four arms. The returned evidence includes those digests. Earlier
  work reported a separate compiler check at `-O2 -ftrivial-auto-var-init=pattern`.
  This reader uses `-O3` and checks the same recorded digests.
