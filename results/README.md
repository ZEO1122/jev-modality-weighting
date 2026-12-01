# Results

Aggregate results of *Jev-Guided Modality Weighting from Multimodal Observation Descriptions for Depression Detection* (manuscript version V2_8). No participant-level data are included.

## Files

| File | Format | Contents |
|---|---|---|
| [`test_evaluation/public_summary.json`](test_evaluation/public_summary.json) | JSON | Machine-readable summary of the test evaluation |
| [`test_evaluation/test_results_table.csv`](test_evaluation/test_results_table.csv) | CSV | Machine-readable test results by configuration |
| [`performance_en_V2_8_Codex.tex`](performance_en_V2_8_Codex.tex) | LaTeX | Table `tab:results`: development and test performance, 20 configurations |
| [`contrasts_en_V2_8_Codex.tex`](contrasts_en_V2_8_Codex.tex) | LaTeX | Table `tab:contrasts`: 11 paired test Macro-F1 contrasts with bootstrap intervals |
| [`diagnostics_en_V2_8_Codex.tex`](diagnostics_en_V2_8_Codex.tex) | LaTeX | Table `tab:diagnostics`: weight-exchange diagnostics |

The machine-readable files were produced by [`../experiments/jev_router/test_evaluation/`](../experiments/jev_router/test_evaluation/) under [`protocol.json`](../experiments/jev_router/test_evaluation/protocol.json). The LaTeX files are the manuscript floats with their original filenames.

## Evaluation setting

| Item | Value |
|---|---|
| Dataset | DAIC-WOZ ([`../docs/DATA_ACCESS.md`](../docs/DATA_ACCESS.md)) |
| Participants | 32 development, 46 test |
| Seeds | Five, paired across configurations |
| Configurations | 20 ([`../docs/COMPARISONS.md`](../docs/COMPARISONS.md)) |
| Metrics | Macro-F1, recall, average precision (AP) |
| Aggregation | Mean and sample standard deviation over seeds |

## Summary

Test set, mean over five paired seeds, weighting location 2.

| Configuration | Source condition | Macro-F1 | AP |
|---|---|---|---|
| No adjustment | `P_FINAL_UNIFORM` | 0.6649 | 0.6195 |
| Learned gate, Combined records | `S_EAV_LEARNED` | 0.6711 | 0.6293 |
| Response-specific Jev, Combined records, interpretability | `S_EAV_JEV` | 0.6928 | 0.6056 |

Standard deviations over seeds and the remaining 17 configurations are in `performance_en_V2_8_Codex.tex` and `test_evaluation/test_results_table.csv`.

## Reading each table

### `performance_en_V2_8_Codex.tex`

- Each row is one configuration; row groups follow record content and assessment protocol.
- Entries are mean and sample standard deviation over five paired seeds.
- The two No adjustment rows are identical because unit multipliers make Location 1 and Location 2 equivalent.
- The highest mean test Macro-F1 (0.6928) belongs to Combined records with interpretability scoring and response-specific Jev weights. This advantage does not hold across metrics or configurations.

### `contrasts_en_V2_8_Codex.tex`

- Eleven exploratory differences in test Macro-F1.
- Except for the placement contrast, each value is the first condition minus the second.
- The placement contrast uses Base records: Jev minus learned gate at each location, then the Location 1 difference subtracted from the Location 2 difference.
- Intervals are 95% paired bootstrap intervals: participants are resampled within class 10,000 times, and the same resample is applied to every condition and seed.
- All 11 intervals include zero. They are not adjusted for multiple comparisons.
- The contrast between the best Jev condition and No adjustment is not among the 11.

### `diagnostics_en_V2_8_Codex.tex`

- Covers the seven response-specific configurations.
- Complete weight vectors are exchanged within a participant or across participants answering the same question, with the model and numerical inputs fixed.
- Each configuration and mode uses 100 permutations for each of five seeds and all 46 test participants (23,000 repeated predictions).
- Reported: exchanged-minus-original Macro-F1, mean absolute change in positive-class probability, and percentage of predictions whose binary decision changes.
- The absolute mean Macro-F1 change is at most 0.0046 and the largest decision-change rate is about 1.73%.

## Uncertainty

With 46 test participants, five seeds, unadjusted intervals that all include zero, and an inconsistent ranking across metrics, the results do not establish that Jev weighting improves prediction. Seed standard deviations describe training variability only; the bootstrap intervals additionally reflect participant sampling. See [`../docs/LIMITATIONS_AND_PROVENANCE.md`](../docs/LIMITATIONS_AND_PROVENANCE.md).

## Typesetting the tables

Each `.tex` file is a complete float and can be included with `\input{}`. The labels are `tab:results`, `tab:contrasts`, and `tab:diagnostics`. The preamble must provide the packages used inside the floats; check each file for the commands it uses (for example `booktabs` rules).

## Relation to the synthetic example

The values printed by [`../demo/weighting.py`](../demo/weighting.py) come from hand-written inputs and illustrate the score-to-multiplier arithmetic only. They are not results and should not be compared with the files in this directory.

## Regenerate the manuscript tables

From the repository root, run `python3 scripts/rebuild_tables.py --output build/tables`. The renderer reads the [development aggregates](jev_v2/results_20_conditions.json) and [test aggregates](test_evaluation/public_summary.json) and writes English and Korean LaTeX tables.
