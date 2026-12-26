# Action-vs-polarity decision reanalysis

Public excerpt of the 2 September 2026 reanalysis (`EIEL-DOC-002540`), covering the frozen identities, measurements, and interpretation. See the [lineage and reproduction report](../lineage-and-reproduction.md#action-and-polarity-interventions--2-september-2026) for the campaign overview.

Source report SHA-256 `9de8934c0e9f0a4690f9459451f0faaafd4f8b2f8ed88d80ce456fb1dfad3094`.

## Frozen identities

| Item | SHA-256 |
|---|---|
| Request | `b676cfc6d29f5da9644fce376b350a28066a8add6be64c0e8357c20ff97c2962` |
| Source HEAD | `a03fa973983f4256ba5e494905e79ed87fe6ab69` |
| Input capsule | `84b58cf5aefa35d33e51144085cd7c4a10fcc3521973f2c064edd6ed046dd73f` |
| Atlas file | `46bc5c8b3ff25dbc4feb1a1d6a4cdc169d909fbc0b222ffe3e46cbbe96ce516c` |
| Atlas result | `06971d202e9da042dcd3aab12fbc71c51b1955b1706742e2c52cbe89eb0c4459` |
| Strategy-attribution result | `157b968bad7557bde319fd36fe5e8abf990f4b75666f95c17cc0c3de84bbb327` |

The reanalysis used the frozen allocation map to identify the four backgrounds,
the A/B directed pair cells, and the four gate modes. There are 16 compact
world rows per background/pair/gate cell.

## Decision-stage sufficiency

The compact result preserves `reproduction_funnel.all_agents` totals, including
an all-agent `mate_candidate_count`. It does not preserve the authenticated,
direction-specific focal candidate-stage endpoint required by the frozen rule:
the focal eligible/evaluation denominator and focal candidate opportunities
(with reciprocal-choice and attempt-stage attribution) for each directed cell.
An all-agent total cannot be substituted for that directed endpoint.

**Single missing compact statistic:** `focal_candidate_stage_endpoint_v1` for
each directed background/pair/gate cell, carrying the authenticated
`focal_eligible_count`, `candidate_opportunity_count`, and derived
`candidate_rate` as one stage-endpoint record.

Therefore all candidate rates and candidate rescue fractions below are
`INDETERMINATE`; they are not zero and no candidate-stage gate is inferred from
births.

### A direction (`A112<-B`)

| Background | Recipient G0 candidate rate | Donor G0 | Donor G1 | Donor G2 | Donor G3 | G1 rescue | G2 rescue | G3 rescue |
|---|---|---|---|---|---|---|---|---|
| 4409 | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE |
| 1103 | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE |
| 2207 | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE |
| 3301 | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE |

### B direction (`B112<-A`)

| Background | Recipient G0 candidate rate | Donor G0 | Donor G1 | Donor G2 | Donor G3 | G1 rescue | G2 rescue | G3 rescue |
|---|---|---|---|---|---|---|---|---|
| 4409 | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE |
| 1103 | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE |
| 2207 | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE |
| 3301 | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE | INDETERMINATE |

The frozen `<0.1`, `0.1 to <0.5`, `0.5 to <0.9`, and `>=0.9` rescue bands
therefore cannot be assigned for the candidate stage.

## Population/reproductive intervention result

The following compact outcome table is retained separately from the missing
candidate-stage decision. Births are mean total world birth events over the 16
worlds in each background/direction/gate cell. Survival is terminally surviving
worlds out of 16.

| Background | Direction | G0 births / survival | G1 births / survival | G2 births / survival | G3 births / survival |
|---|---|---:|---:|---:|---:|
| 4409 | A | 0 / 0/16 | 0 / 0/16 | 33,006.375 / 16/16 | 30,754.500 / 16/16 |
| 4409 | B | 0 / 0/16 | 0 / 0/16 | 30,970.125 / 16/16 | 31,118.125 / 16/16 |
| 1103 | A | 0 / 0/16 | 0 / 0/16 | 28,821.875 / 16/16 | 29,043.875 / 16/16 |
| 1103 | B | 0 / 0/16 | 0 / 0/16 | 28,855.000 / 16/16 | 29,142.500 / 16/16 |
| 2207 | A | 0 / 0/16 | 0 / 0/16 | 28,768.875 / 16/16 | 28,852.125 / 16/16 |
| 2207 | B | 0 / 0/16 | 0 / 0/16 | 28,764.500 / 16/16 | 28,994.125 / 16/16 |
| 3301 | A | 0 / 0/16 | 0 / 0/16 | 28,178.250 / 16/16 | 28,344.250 / 16/16 |
| 3301 | B | 0 / 0/16 | 0 / 0/16 | 28,357.875 / 16/16 | 28,636.750 / 16/16 |

Across all four backgrounds, the matched recipient-compatible G0 references
were A: 17,315.906 mean births and 36/64 surviving worlds, and B: 48,032.656
mean births and 64/64 surviving worlds. Donor-incompatible cells had:

| Direction | G0 donor births / survival | G1 donor births / survival | G2 donor births / survival | G3 donor births / survival |
|---|---:|---:|---:|---:|
| A | 0 / 0/64 | 0 / 0/64 | 29,693.844 / 64/64 | 29,248.688 / 64/64 |
| B | 0 / 0/64 | 0 / 0/64 | 29,236.875 / 64/64 | 29,472.875 / 64/64 |

This supports the population-level result:

`POLARITY_NEUTRALIZATION_RESCUES_REPRODUCTION_AND_VIABILITY`

It does not by itself establish the preregistered candidate-stage causal gate
decision.

## G2 versus G3

Candidate rates: **INDETERMINATE** because the directed candidate-stage
endpoint is not in the compact result.

For the available all-agent compact funnel, reproductive rate is calculated as
`births_as_parent_count / reproduction_eligible_count`, averaged per world:

| Direction | G2 reproductive rate | G3 reproductive rate | Difference (G3-G2) | Ratio | Terminal survival |
|---|---:|---:|---:|---:|---:|
| A donor | 0.024097337 | 0.023616676 | -0.000480661 | 1.020x | 64/64 vs 64/64 |
| B donor | 0.023641190 | 0.023776360 | +0.000135170 | 1.006x | 64/64 vs 64/64 |

Mean-birth differences were -445.156 for A and +236.000 for B, with ratios
1.015x and 1.008x respectively. The normalized reproductive-rate differences
are below the frozen 0.05 threshold and all ratios are below 2x. Thus the
available population outcomes show no material incremental G3 effect over G2;
the candidate-stage comparison remains indeterminate.

## Background replication

The following are population-level outcome classifications, not candidate-stage
gate classifications:

| Background | A action-only G1 | A polarity-only G2 | A combined G3 | B action-only G1 | B polarity-only G2 | B combined G3 |
|---|---|---|---|---|---|---|
| 4409 | no rescue | rescue | rescue | no rescue | rescue | rescue |
| 1103 | no rescue | rescue | rescue | no rescue | rescue | rescue |
| 2207 | no rescue | rescue | rescue | no rescue | rescue | rescue |
| 3301 | no rescue | rescue | rescue | no rescue | rescue | rescue |

A-direction backgrounds supporting population polarity rescue: **4/4**.

B-direction backgrounds supporting population polarity rescue: **4/4**.

Overall population mechanism consistency: **consistent across all four frozen
backgrounds in both directions**.

Action-only near-recipient candidate rescue backgrounds: **not decidable**.

Polarity-only near-recipient candidate rescue backgrounds: **not decidable**.

Combined near-recipient candidate rescue backgrounds: **not decidable**.

## Final decision and interpretation

Candidate-stage preregistered decision:

`GATE-H — EVIDENCE_INSUFFICIENT_FOR_CANDIDATE_STAGE_DECISION`

Equivalent decision state: `NOT_DECIDABLE_FROM_COMPACT_OUTPUT`.

The compact outcome is sufficient to preserve the narrower statement that,
under the frozen four-background synthetic runtime controls, polarity
neutralization produced robust donor-incompatible reproduction and terminal
viability while action-gate equalization alone did not. The result is not a
claim that locus112 is a universal mating gene, that trait-0 polarity is
universal, that natural evolution behaves as G2, or that action policy is
irrelevant. It is also not a biological-sex, natural-origin, production, or
Qualification claim.

## Observation sufficiency and integrity

- 1,024 compact world rows were present.
- All world rows had terminal metrics and exact strategy identity.
- Dispatch tick count was 5,000 for every world; dropped-record count was zero.
- Each world carried 15 compact observation snapshots.
- Full hereditary identity/funnel attribution was not requested by this run and
  was not used for this reanalysis.
- The population result is observation-sufficient; the directed candidate-stage
  decision is not.

Amended certificate `EIEL_ACTION_POLARITY_CAUSAL_RESULT_CERTIFICATE_V1_1`:
**NOT EMITTED**, because its required candidate-stage rescue table cannot be
authenticated from the promoted compact products. The original report and
closeout remain historical and unchanged.
