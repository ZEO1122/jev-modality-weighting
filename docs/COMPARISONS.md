# Comparisons

The comparison design of the study. The values are in the [performance table](../results/tables/performance_en.tex) and the [paired-contrast table](../results/tables/paired_contrasts_en.tex).

## Research questions

- **RQ1: Does Jev weighting improve prediction?** Response-specific Jev weights are compared with No adjustment (no additional multipliers) and with a learned gate that receives the same records.
- **RQ2: Is separate assessment of each response needed?** Response-specific Jev weights are compared with two average-weight controls, Global mean and Question mean.

## Weighting conditions

| Condition | What supplies the multipliers | Notes |
|---|---|---|
| No adjustment | None (unit multipliers) | Tests the predictor alone |
| Learned gate | A gate trained jointly with the predictor | Pools frozen RoBERTa first-token vectors from 510-token record blocks by content length, then a 32-unit ReLU layer and three logits give 3 x softmax weights. Uses no Jev outputs. Matches input information, not model capacity or pretraining |
| Global mean | Average converted Jev multiplier per modality | Averaged over eligible, unaugmented training responses, including neutral fallbacks |
| Question mean | Average converted Jev multiplier per modality and question | Questions with fewer than five examples use the global mean |
| Response-specific Jev | Jev multipliers for each response | `jev-1.13.0` without fine-tuning |

Each control trains a separate predictor and applies its average only to eligible responses.

## Factors

- **Weighting location.** Location 1 scales the query slot's softmax attention row in block 2 before value aggregation, without row renormalization. Location 2 scales the final representation after both blocks, before modality concatenation. Only one location is used per configuration. Unit multipliers make the two locations equivalent, which is why the two No adjustment rows of the table are identical.
- **Record content.** Base; Base plus audio windows; Base plus visual bins; Combined (both extensions). The extensions change the records given to Jev and to the learned gate, not the predictor's numerical inputs.
- **Assessment protocol.** Interpretability scoring (default), relevance scoring, and pairwise comparison. Protocol labels describe the source of Jev-derived weights, not a procedure performed by the learned gate.

Defaults are Location 2 and interpretability scoring. Question-mean controls use Combined records only.

## The 20 configurations

Row labels and source-condition identifiers follow the performance table.

| Table group | Location | Weighting | Source condition |
|---|---|---|---|
| Base (query row) | 1 | No adjustment | `P_QUERY_UNIFORM` |
| Base (query row) | 1 | Learned gate | `P_QUERY_LEARNED` |
| Base (query row) | 1 | Global mean | `P_QUERY_GLOBAL_MEAN` |
| Base (query row) | 1 | Response-specific Jev | `P_QUERY_JEV` |
| Base (final representation) | 2 | No adjustment | `P_FINAL_UNIFORM` |
| Base (final representation) | 2 | Learned gate | `P_FINAL_LEARNED` |
| Base (final representation) | 2 | Global mean | `P_FINAL_GLOBAL_MEAN` |
| Base (final representation) | 2 | Response-specific Jev | `P_FINAL_JEV` |
| + Audio windows | 2 | Learned gate | `S_EA_LEARNED` |
| + Audio windows | 2 | Response-specific Jev | `S_EA_JEV` |
| + Visual bins | 2 | Learned gate | `S_EV_LEARNED` |
| + Visual bins | 2 | Response-specific Jev | `S_EV_JEV` |
| Combined (interpretability) | 2 | Learned gate | `S_EAV_LEARNED` |
| Combined (interpretability) | 2 | Global mean | `S_EAV_GLOBAL_MEAN` |
| Combined (interpretability) | 2 | Question mean | `S_EAV_SLOT_MEAN` |
| Combined (interpretability) | 2 | Response-specific Jev | `S_EAV_JEV` |
| Combined (relevance) | 2 | Response-specific Jev | `J_EAV_Q1` |
| Combined (pairwise) | 2 | Global mean | `J_EAV_Q2_GLOBAL_MEAN` |
| Combined (pairwise) | 2 | Question mean | `J_EAV_Q2_SLOT_MEAN` |
| Combined (pairwise) | 2 | Response-specific Jev | `J_EAV_Q2` |

Twenty configurations times five paired seeds give 100 fits.

## Paired contrasts

The [paired-contrast table](../results/tables/paired_contrasts_en.tex) reports 11 exploratory differences in test Macro-F1.

- Except for the placement contrast, each value subtracts the second condition from the first.
- The placement contrast uses Base records: Jev minus learned gate at each location, then the Location 1 difference subtracted from the Location 2 difference.
- Extension contrasts compare Location 2 Jev interpretability conditions with Base. All remaining contrasts use Combined records.
- Intervals are paired bootstrap 95% intervals: participants are resampled within each class 10,000 times, with the same resample applied to every condition and seed.
- The intervals are not adjusted for multiple comparisons. All 11 include zero.
- The direct comparison of the best Jev condition with No adjustment is not among the 11 contrasts.

## Weight-exchange diagnostic

The [diagnostics table](../results/tables/weight_exchange_diagnostics_en.tex) covers the seven response-specific configurations. Complete weight vectors are exchanged within a participant or across participants answering the same question, with the model and numerical inputs fixed. Each configuration and mode uses 100 permutations for each of five seeds and all 46 test participants (23,000 repeated predictions). Reported are exchanged-minus-original Macro-F1, mean absolute change in the positive-class probability, and the percentage of predictions whose binary decision changes.
