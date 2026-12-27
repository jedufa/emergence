# Can moving away from waste rescue the two-sign transfer?

**Exploratory screen.** A stronger general tendency to move rescued only one of 16 origins, and reducing that tendency rescued the same one. Giving the policy a stronger response specifically to local waste improved reproduction more consistently. At most three populations survived without extra waste clearance under any single intervention. Extra clearance kept all 14 populations with available donors alive.

## Test

Reuse the first 16 [prospective panel](../PLAN.md) origins in order, four for each mapping of favorable signs. The same 14 had donors in the sequential hard stage. The two missing-donor hosts start with ordinary genes and blank networks as in the panel. Keep all 16 in the denominator. The 48 records for the hard donor, intact recipient and ordinary-clearance recipient matched all original population, reproduction, decision and intake counters.

Each host begins with one complete transplant. Make a separate copy for each condition. Keep both new mutation rates at zero and allow recombination and reproduction for 1,800 ticks. The two baseline controls use the full genome with extra clearance every tick or ordinary clearance alone. All other hosts use ordinary clearance.

* **Intercept** adds the indicated integer to both copies of each founder's four movement intercepts. Feature 0 is the constant 32. Native expression uses the integer midpoint of each pair of alleles.
* **Waste** is a separate engineered intervention that leaves the intercepts alone. Add the indicated integer to each movement weight for existing feature 9 on both copies. This feature is local waste divided by four, rounded down, minus 16, limited to a signed byte. The change discourages movement at clean sites and favors it as waste builds up. It supplies no information about which neighbor is cleaner.

All edits are at founding. No direction, action or reward is prescribed. Attack, gather and rest coefficients are unchanged. The screen changed neither the donor training environment nor the recipient's normal resource rules. The policy edits are investigator-supplied. The experiment cannot show whether either change is accessible by evolution.

## Results at 1,800 ticks

Survival counts are out of 16. Ticks are mean active ticks capped at 1,800. Breeders are mean distinct recipient-born individuals that became parents. W/L compares that count against ordinary clearance within each origin and omits ties. Attempt and move rates divide by all decisions pooled across origins. Exposure is mean local waste at the agent's site just before acting, also pooled. Spoiled is the percentage of nonempty gathers with negative intake.

| Intervention | Survive | Ticks | Breeders | Attempts | Moves | Exposure | Spoiled | W/L |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Extra clearance | 14 | 1635 | 6413 | 0.531% | 0.112% | 26.5 | 13.4% | 15/1 |
| Ordinary | 0 | 675 | 883 | 0.725% | 0.204% | 87.2 | 25.3% | 0/0 |
| Intercept −16 | 1 | 675 | 1033 | 0.018% | 0.005% | 89.5 | 22.0% | 4/10 |
| Intercept +4 | 0 | 634 | 785 | 1.413% | 0.372% | 86.0 | 26.3% | 7/7 |
| Intercept +8 | 1 | 653 | 1028 | 2.499% | 0.700% | 83.2 | 25.5% | 7/7 |
| Intercept +12 | 1 | 648 | 1152 | 4.496% | 1.283% | 79.3 | 25.6% | 6/8 |
| Intercept +16 | 0 | 521 | 689 | 8.317% | 2.864% | 68.2 | 32.9% | 6/8 |
| Intercept +20 | 0 | 466 | 496 | 13.566% | 5.644% | 52.6 | 37.6% | 2/12 |
| Intercept +24 | 0 | 365 | 302 | 20.447% | 10.369% | 31.0 | 43.5% | 0/14 |
| Intercept +28 | 0 | 286 | 163 | 26.834% | 15.567% | 17.0 | 48.3% | 0/14 |
| Intercept +32 | 0 | 224 | 103 | 31.494% | 19.594% | 10.3 | 52.2% | 0/14 |
| Intercept +36 | 0 | 141 | 22 | 69.872% | 49.167% | 6.3 | 53.1% | 0/16 |
| Intercept +40 | 0 | 121 | 9 | 78.815% | 56.841% | 3.7 | 55.5% | 0/16 |
| Waste +8 | 2 | 745 | 1507 | 0.685% | 0.191% | 88.1 | 20.0% | 8/6 |
| Waste +16 | 1 | 699 | 1127 | 1.114% | 0.251% | 85.8 | 23.4% | 10/4 |
| Waste +24 | 1 | 724 | 1306 | 2.057% | 0.411% | 83.1 | 23.2% | 11/3 |
| Waste +32 | 2 | 762 | 1603 | 2.589% | 0.538% | 81.6 | 22.7% | 14/0 |
| Waste +48 | 0 | 603 | 951 | 4.460% | 1.002% | 74.2 | 27.0% | 13/1 |
| Waste +64 | 2 | 708 | 1609 | 6.138% | 1.470% | 71.1 | 23.7% | 14/0 |
| Waste +80 | 3 | 766 | 1245 | 7.358% | 1.945% | 63.3 | 26.9% | 13/1 |

### What changed

* All three intercept survivors were the same origin, 840019652. Its original population died at tick 1,742 with 1,701 completed moves. Both −16 with just eight moves and +12 with 6,809 moves left hundreds of agents at the endpoint. This origin was already close to the observation cutoff.
* At waste +64, **14 of 14 available donors** gained breeding children relative to ordinary clearance. Both missing-donor hosts tied. The mean paired gain was 726, the median 208.5. Two origins contributed 9,120 of the 11,616 additional breeders. Waste +32 also improved reproduction in the same 14. They are repeated measurements on the same small panel.
* At waste +80, origins 840010936, 840019652 and 840032726 ended with 458, 16 and 166 living agents. During the final 450 ticks, 1,181, 188 and 902 additional individuals respectively became parents. The second population survived with fewer total breeders than its extinct ordinary counterpart. Survival and reproductive output can disagree. Persistence beyond tick 1,800 remains unknown.

### What movement costs

With waste +64, 45,289 of 189,096 attempts succeeded. Of these completed moves, 35,307 reached a cleaner site. Occupied targets blocked 143,227 attempts. Contention for the same vacant target explains the other 580. Blocked attempts still pay the native movement cost. The mean additional movement debit rose from 0.020 per decision under ordinary clearance to 0.157. At intercept +32 it reached 0.911.

Waste of 32 or higher reduces potential resource growth. At 160 or higher that penalty cancels even the largest raw growth. The share of decisions at sites with at least 160 waste fell from 2.45% under ordinary clearance to about 0.01% at waste +64. Exposure also fell sharply under high constant movement, yet many of these agents died early. Longer-lived populations contribute more decisions and can accumulate more waste. These comparisons do not isolate the effect of the waste reduction. Movement costs, decisions forgone and a mismatch between remembered and current sites can all matter.

The 16 origin pairs are reused across 18 interventions. Selecting the best observed setting inflates apparent performance. Treat these numbers as a screen for a prospective experiment on new origins, with a preselected coefficient and a longer endpoint.

## Reproduce

From this directory with C++20, Python and NumPy, supply the existing full panel CSV and a new output directory.

```bash
python3 screen.py /path/to/locked.csv /tmp/duet-movement
python3 screen.py /path/to/locked.csv /tmp/duet-movement --score-only
```

The observation code shadows each native decision after waste clearance and site updates. It checks predicted gather counts and movement winners against the unmodified transition. When a moving agent dies, its death event identifies its final site even if another individual takes its slot. The raw per-origin files feed `observations.csv` and `summary.csv`. The latter retains both all-start and donor-available denominators at 450, 900, 1,350 and 1,800 ticks. Except for newly qualifying breeders in the last interval, the counters are cumulative. Blank rates have no eligible denominator.
