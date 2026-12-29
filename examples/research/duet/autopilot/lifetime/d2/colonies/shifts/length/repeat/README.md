# A third origin found the same six-state behavior

29 December 2026 · [Plan](PLAN.md) · [Results](results.json) · [Independent check](certificates.json) · [First cohort](../README.md)

Among 512 fresh starts, 464 reached the branch point. The same 457
remained occupied in both conditions after another 262,144 ticks.
The [corrected second build](../../noise/boundary/README.md) generated
this cohort. All three predictions in the replication plan held.

- Pool 9100098 ended with 21 exact residents in eight distinct
  genotypes. Every one minimized to six reachable, distinguishable
  states. Each scored 2,896 out of 3,072 on the separate assessment.
  Neither arm had an exact uniform draw. Alongside the original pools
  9000263 and 9000409, we have three origins in 1,024 assignments.
- Active access to the third bit added 4,077,864 births. There were
  284 increases, 173 decreases and 55 ties, with paired p below
  0.000001. The active population also displaced more residents.
- On the new challenge, active draws lost 53,330 correct first
  decisions and 163,107 energy. Correct decisions rose in 149
  assignments and fell in 247, with 116 ties and p below 0.000001.

The rare ability and the typical cost coexist. Together with the
[matched-time comparison](../cycles/README.md) this motivated a
check of whether evolution had learned to exploit the missing
lengths. The [distribution intervention](../coverage/README.md)
uses the first 256 starts here. Do not count them again.

## Reproduce

From the repository root, the last two commands can use the stored
ledger directly. The packer only concatenates adjacent files in order.
The digest of the complete sequence stays constant.

```sh
m=examples.research.duet.autopilot.lifetime.d2.colonies.shifts.length
d=examples/research/duet/autopilot/lifetime/d2/colonies/shifts/length/repeat
python3 -BS -m "$m.repeat.run" fresh --generate --jobs 4
python3 -BS -m "$m.repeat.pack" fresh combined
diff -qr combined "$d/ledger"
python3 -BS -m "$m.repeat.run" "$d/ledger" | cmp - "$d/results.json"
python3 -BS -m "$m.certify" "$d/ledger" --sample repeat | cmp - "$d/certificates.json"
```
