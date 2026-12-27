# Does one favorable mutation draw explain the repeated recoveries?

All [512 confirmation fields](CONFIRM.md) shared the same first birth.
Fourteen intact populations survived, zero after undo. That measures
the consequences of this draw conditional on its presence. It leaves
open how often another mutation history could get there. This is a new
test in the same starting population, fixed before running the panel.

## 1,024 new pairs of food and mutation histories

For i from 0 to 1,023 use food key 3930000053 + 12109i, and XOR the
first word of the per-tick key with 1+i **only for point mutation of
the extra controller at high risk**. Leave storage size draws, native
mutation, inheritance choices, the environment and all development on
their usual schedules. This changes which alleles mutate and by how
much, without deliberately favoring or excluding any circuit. It does
not randomize the entire history. Keep every failure.

Start with the unmodified 4082144908 development to 57,600. Follow
four private copies through 72,000 on each food field.

1. Ordinary point stream, no intervention, as in the earlier panel.
2. Varied point stream as specified above. No introduced alleles.
3. Same varied stream with the allele at 0→3 on copy 1 of 171459 set
   to +1 only at that birth, leaving all other changes as drawn. Check
   the two parents, copies, step and inherited unmutated zeros before
   intervention. Report any mismatch, leave ineligible cases untreated.
4. As in 2 with the third reading replaced by the second during scoring.

Report the as-drawn values on both strands, challenge births and final
census, physical descent from 171459 and uninterrupted positive sign
on its second strand. Count natural alternatives where a population
survives with a different value on that strand at birth. This permits
later mutations to restore the same connection. It does not identify
the causal path for those survivors.

Test 1 versus 2, 3 versus 2 and 2 versus 4 using two-sided paired
exact sign tests on survival, dropping ties and multiplying by three,
adjusted p below 0.05. Report discordances both ways. No pooling with
previous fields. Reproduce the four histories of the first varied
success (or first field if none) with the alternate build. Reproduce
an earlier ordinary success and verify that the mask affects just the
intended mutation call. Recompute inheritance on every transmission.
