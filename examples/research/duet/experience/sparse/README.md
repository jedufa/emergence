# Random two-action starts

The [frozen plan](PLAN.md) defines the founders, controls, timing and
16 comparisons. The [runner](study.py) uses g++ with C++20 and Python
with NumPy. Choose new output paths. The two fixed demonstrations replay
near origin 0, even if it dies early. Each begins with 256 founders.

```sh
d=examples/research/duet/experience/sparse
python3 -B "$d/test_sparse.py"
python3 -B "$d/study.py" direct.csv --one 0
python3 -B "$d/study.py" gradual.csv --one 0 --gradual
python3 -B "$d/study.py" distant.csv --one 0 --arm far
python3 -B "$d/study.py" restricted.csv --one 0 --arm recent
```

For the panel and an independent file recheck run

```sh
python3 -B "$d/study.py" full.csv --jobs 2 > effects.csv
python3 -B "$d/study.py" full.csv --check > checked.csv
cmp effects.csv checked.csv
```

One panel has 48 matched origin sets, 144 starts and 5,376 windows.
Use `--part START STOP` for contiguous index ranges, exclusive of STOP,
then `python3 -B "$d/study.py" full.csv --join first.csv second.csv > effects.csv`
in origin order. The join requires every row exactly once. Avoid combining
solo runs with a panel. Only tuning the number of workers changes the
parallelism. Each world runs serially on one CPU.

## Reading the rows

* `rest_first` and `food_first` count individual founders with rest/gather
  or gather/rest schedules. `adjacent` counts designated horizontal pairs
  matching in one of these two orders. Other neighbors can also mate.
* `first_birth`, `first_descendant`, `first_wide` and `first_deep` count
  completed ticks since founding. Wide and deep mean width and structural
  depth respectively of at least two at birth. `generations` is the maximum
  over all births so far of one plus the larger parental distance.
* `start` is the number of completed ticks at the beginning of a window.
  `hazard` is the scheduled risk per 1024 and `risk` counts decisions at
  spoiled sites. After extinction future rows keep the final clock and
  ancestry, with zero ticks and no new events. `active` counts survivors.
* `probes` counts eligible matched decisions. `favors` and `avoids` count
  switches to or away from gathering when a loss is replaced with a gain.
  `same` includes switches among non-gather actions. Restricted trajectories
  report `altered` score vectors instead of matched probes.
* `hard` follows source directly. `later` follows the flat wait and `peak`
  follows the rise. `short` and `blind` limit older readings from the direct
  and rising checkpoints respectively. The recent arm does this from birth.
