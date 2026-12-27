# Can a gentler curriculum prevent extinction under transport?

**Exploratory screen.** Reuse only the first 12 [recovery](../RECOVERY_PLAN.md) origin pairs, including the three successes under the original transport schedule. The four sign conventions occur three times each. These origins informed the design, so the results cannot confirm a scheduling effect.

## Method

The same W32 world, two signs, three zero-initialized recurrent units, gain 96 and native mutation apply throughout training. Additional circuit mutation remains at 8 per 1,024. Local waste transport uses divisor four before ordinary decay. There is no extra waste removal. Each schedule runs 12,000 preparatory ticks and 2,400 fully difficult ticks unless the population dies. We transplant the entire genome to fresh scattered hosts, freeze both mutation processes and retain ordinary recombination. If no donor remains the recipient starts with standard genes and a blank circuit. The test continues for 1,800 then 5,400 ticks at full exposure. A late breeder must be born and become a parent in the second interval.

All schedule differences are in the first 20 blocks of 600 ticks each. A and B denote spoilage risks per 1,024 when the respective sign is unfavorable. The exact sequences are in [schedule.hpp](schedule.hpp).

* **transport** repeats recovery. A and B are (256, 0), (640, 0), (576, 288) and (704, 576) across intervals of 6, 4, 5 and 5 blocks.
* **both_smooth** raises both from 96 to 864. **both_coarse** holds the same mean risk per sign within each of the four intervals at 136, 256, 448 and 736. Matching mean sign risks does not exactly match the probability of at least one hazard. **both_early** begins at 192 and reaches 880.
* **a_leads** raises A from 192 to 944. B starts after 6 blocks and reaches 800. **b_leads** swaps the two. **a_later_b** keeps the A progression and delays the B ramp until after 10 blocks. **a_gate** uses recovery's first two intervals and then A of at least 704 while raising B on the same later ramp.
* Four additional schedules were designed after viewing interim outcomes. **a_dip** tapers A as B comes in, keeping average spoilage near 31% for a nonselective gatherer during the switch. **both_hold** extends a joint intermediate plateau. **a_skew** adds 96 to A and subtracts 96 from B relative to the smooth schedule. **alternate** reverses that skew every two blocks. These last two have identical expected spoilage for nonselective gathering.

## Findings

Living populations out of 12 at donor milestones and after 7,200 recipient ticks. Wins and losses compare recipient survival within origin against the original schedule. Breeders are mean distinct late breeders over all 12 starts, rounded to integers. All endpoint survivors produced late breeders. No recipient died after the first 1,800 ticks.

| Schedule | 3,600 | 6,000 | 9,000 | 12,000 | 14,400 | Transfer | Wins/losses | Breeders |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| transport | 12 | 10 | 9 | 4 | 3 | 3 | — | 5,882 |
| both_smooth | 12 | 12 | 6 | 4 | 4 | 4 | 3/2 | 7,923 |
| both_coarse | 12 | 12 | 5 | 3 | 3 | 3 | 2/2 | 5,948 |
| both_early | 10 | 9 | 5 | 5 | 4 | 4 | 2/1 | 7,849 |
| a_leads | 12 | 12 | 11 | 6 | 5 | 3 | 3/3 | 5,937 |
| a_later_b | 12 | 12 | 11 | 5 | 5 | 5 | 5/3 | 10,090 |
| a_gate | 12 | 10 | 8 | 4 | 4 | 4 | 3/2 | 7,907 |
| b_leads | 12 | 12 | 12 | 2 | 2 | 2 | 1/2 | 3,957 |
| a_dip | 12 | 10 | 10 | 5 | 3 | 3 | 3/3 | 6,014 |
| **both_hold** | **12** | **12** | **12** | **8** | **6** | **6** | **4/1** | **12,061** |
| a_skew | 12 | 12 | 9 | 5 | 4 | 4 | 3/2 | 7,996 |
| alternate | 12 | 12 | 3 | 2 | 2 | 2 | 2/3 | 3,962 |

Every origin survived under at least one of the first eight schedules. The five successful transfers under **a_later_b** shared no origins with the three original successes. Keeping all sources alive to 9,000 ticks can still give poor transfers, as seen with **b_leads**.

The selected **both_hold** schedule used equal risks of 144, 224, 320, 480 and 672 for 3,600, 2,400, 3,000, 1,800 and 1,200 ticks respectively before full exposure. It also reduced mean preparatory spoilage for indiscriminate gathering from 32.77% to 27.10%. For independent fair signs the expected probability is `1 − (1 − A/2048)(1 − B/2048)`. This schedule changes both ordering and overall difficulty. Four paired gains and one loss in a selected arm warrant an [independent comparison](PLAN.md). They leave substantial uncertainty about the effect.

## Reproduce

From this directory with C++20, Python and NumPy, supply the existing recovery CSV and a new output directory. Only the first 12 complete origin blocks are read.

```bash
python3 ramp.py /path/to/recovery.csv /tmp/duet-ramp --jobs 2
python3 ramp.py /path/to/recovery.csv /tmp/duet-ramp --score-only
```

Per-origin files feed `observations.csv` and `summary.csv`. Every original recovery control field must match at all seven checkpoints. The two new observations give elapsed ticks within the donor or recipient life and minimum population within each interval, including its initial population. Counts reset at interval boundaries. Elapsed time and environmental state carry across until transfer or extinction.
