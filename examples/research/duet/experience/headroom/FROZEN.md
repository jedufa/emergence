# Does survival still depend on age seven without new mutations?

This is a follow-up after the [primary results](RESULTS.md). We saw
22/48 intact move survivors. One of those had a slightly negative
signed response before the risk increase. The previous challenge
allowed mutation, so a lineage could potentially acquire or improve
its strategy during the challenge itself.

Replay every one of the same 48 move histories, keeping all failures.
Require the 24 mild and four intact hard windows to match the primary
panel exactly **before** analyzing either new branch. At tick 57,600
copy the whole state into two other challenges of 14,400 ticks. Disable
native mutation, chromosome resizing and memory point edits through the
challenge, retaining the actual inherited alleles, mating, segregation,
birth, death and normal memory updates. Verify the native mutation
counter is unchanged and every transmitted memory strand agrees with
its parent. In the first branch keep all observations. In the second
replace the seventh sign at scoring by the same separately keyed fair
sign used previously. No changes to the common mild phase.

Compare survival without new mutation with versus without the genuine
seventh sign using one two-sided exact sign test over 48 paired seeds.
Report wins, losses and ties and require a positive direction and
p below 0.05. This is a separate, retrospective question. Report overlap
with baseline survival and challenge durations descriptively. No new
independent seeds. Do not select or replace seeds based on outcomes.

This can distinguish whether *additional* mutation is necessary in
these replays to retain some age-dependent survival. It cannot freeze
selection, rule out new combinations of inherited alleles, identify a
unique causal mutation, or prove that the initial agents already have
a complete policy. Replacing a sign can also change the ecology that
descendants experience.
