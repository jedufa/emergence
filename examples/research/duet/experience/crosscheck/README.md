# Independent checks of variable-length inheritance

The [Python oracle](test_diploid_oracle.py) computes expected records for 128 synthetic families. The [C++ probe](probe.cpp) uses the actual [growth genotype](../growth/genome.hpp), [trace replay](../growth/field.hpp) and W32 decision code. Run from the repository root with Python and a C++20 g++ compiler.

```sh
python3 -B examples/research/duet/experience/crosscheck/test_diploid_oracle.py -v
```

The check uses one old development initializer to install the foraging policy. It inserts synthetic birth records into a reused slot. No world tick, population comparison or prospective origin is run. It tests controller and inheritance functions directly, leaving ecological and CUDA equivalence outside scope.

The reference represents each locus by its meaning, constructs copy and mutation draws from the counter inputs, and rebuilds edited chromosomes by endpoint names. It independently computes depth in topological order, updates all units from the previous vector, clips in integer arithmetic and applies native score margins with first-maximum ties. It compares all inherited bases, both silent counters per copy, edit counts, depth, history states, motor scores and actions. Both truncated and padded history replays include targeted substitutions.

Cases include unequal diploid lengths, missing addresses in a one-unit copy, both orderings, blank additions, duplication, deletion, saturated edits and disabled mutation. Two chains of width 128 attain the maximum depth of 128 in index order and 13 with signed diploid ranks. Long histories exercise trace wraparound. The C++ checks also verify prefix stability under growth and shared mutation draws.

## Duplication changes more than width

One direct witness starts with input +1, a dormant diagonal −1 and gather weight +1. A single copy gains a duplicate. Under index ordering the old diagonal now supplies an eligible negative edge. After readings 40 then 32 the two states are 32 and −8. Their gather effects cancel. Under rank ordering the ranks tie, the edge remains dormant, and the same two units add 192 gather points together at gain 96.

Thus a duplication can expose dormant wiring or change motor magnitude immediately. Distinguish those effects from subsequent selection for longer memory. The example establishes possibility only.
