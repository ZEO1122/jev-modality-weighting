# Jev-Guided Modality Weighting from Multimodal Observation Descriptions for Depression Detection

**Je-Oh Chun and Sang-Woong Lee**, Gachon University

ICNGC 2026

![Framework overview](assets/framework.png)

The method asks Jev (`jev-1.13.0`, used without fine-tuning) to assess, for each interview response, how informative the text, audio, and visual observation descriptions are. The assessments are converted into three modality multipliers that average to one, and the multipliers scale the modality representations of a depression-screening predictor. The study compares response-specific Jev weights with no adjustment, a learned gate that receives the same records, and average-weight controls on DAIC-WOZ.

## Quick start

The synthetic example needs Python 3 and the standard library only:

```bash
python3 demo/weighting.py
```

The unit tests need Python 3 and `numpy`:

```bash
python -m pip install numpy
python -m unittest discover -s tests -v
```

With NumPy installed, the tests run offline on CPU. To regenerate the six English and Korean table files from the released aggregate JSON, run:

```bash
python3 scripts/rebuild_tables.py --output build/tables
```

For training and participant-level evaluation, see [experiment requirements](#reproducibility-scope).

## From Jev scores to modality weights

For slot `q` and modality `m` in {T, A, V}:

1. **Score.** `s_q^m` is the probability-weighted mean of the four ordered criterion indices 0 to 3.
2. **Eq. (1).** `g_q^m = 3 * s_q^m / (s_q^T + s_q^A + s_q^V)`. For a positive denominator the three multipliers sum to three, so their mean stays at the neutral value one, and each lies in [0, 3].
3. **Neutral fallback.** All three multipliers are one if the response is ineligible, if any sufficiency (Noul) probability is below 0.5, or if the denominator is zero.
4. **Pairwise protocol.** For each modality pair and each presentation order, a modality receives its preference probability plus half the probabilities of equal relevance and insufficient information. Allocations are averaged over the two orders and summed over the two pairs a modality takes part in. Each multiplier lies in [0, 2] and the three sum to three.

[`demo/weighting.py`](demo/weighting.py) implements these four steps on hand-written inputs. Its first synthetic slot has scores T=2.30, A=1.70, V=1.10 and multipliers T=1.3529, A=1.0000, V=0.6471; the synthetic pairwise case gives T=1.4250, A=0.9000, V=0.6750. It also applies Eq. (1) to the rounded case-study scores quoted in the manuscript (2.30, 1.69, 1.16) and recovers the quoted weights 1.34, 0.98, 0.68. These outputs illustrate the arithmetic; they are not experimental results.

The mapping from each method stage to the experiment code is in [`docs/METHOD_MAP.md`](docs/METHOD_MAP.md).

## Data and splits

- **Dataset.** DAIC-WOZ. It is not redistributed here and must be requested from its official distributor under its own terms.
- **Evaluation participants.** 107 training, 32 development and 46 test participants.
- **Seeds.** Five paired seeds per configuration; 20 configurations, 100 fits in total.
- **Stages.** Development-stage code and protocol are in `development_study/`; test-stage code and protocol are in `test_evaluation/`.
- **Labels.** Screening labels derived from a questionnaire, not clinical diagnoses.

Split construction, exclusions, and input features are described in [`docs/DATA_ACCESS.md`](docs/DATA_ACCESS.md). The 20 configurations and two research questions are listed in [`docs/COMPARISONS.md`](docs/COMPARISONS.md).

## Results

Test set, 46 participants, mean over five paired seeds. Weighting location 2 (final representation).

| Configuration | Source condition | Macro-F1 | AP |
|---|---|---|---|
| No adjustment | `P_FINAL_UNIFORM` | 0.6649 | 0.6195 |
| Learned gate, Combined records | `S_EAV_LEARNED` | 0.6711 | 0.6293 |
| Response-specific Jev, Combined records, interpretability | `S_EAV_JEV` | 0.6928 | 0.6056 |

All 20 configurations, development results, recall, and sample standard deviations over seeds are in the [performance table](results/tables/performance_en.tex) and [`results/test_evaluation/test_results_by_condition.csv`](results/test_evaluation/test_results_by_condition.csv).

**Uncertainty.**

- The Jev condition above has the highest mean test Macro-F1 in the table, but the advantage is not consistent across metrics or configurations: its AP is below both comparison rows.
- The [paired-contrast table](results/tables/paired_contrasts_en.tex) reports 11 exploratory paired contrasts in test Macro-F1 with 95% paired bootstrap intervals (10,000 resamples of participants within class, the same resample applied to every condition and seed). All 11 intervals include zero and none is adjusted for multiple comparisons.
- The direct contrast between the best Jev condition and No adjustment is not among the 11.
- In the weight-exchange diagnostic ([diagnostics table](results/tables/weight_exchange_diagnostics_en.tex)), exchanging weight vectors within a participant or across participants answering the same question changes fitted-model predictions little: the absolute mean Macro-F1 change is at most 0.0046 and the largest decision-change rate is about 1.73%.

The results do not establish that Jev weighting improves prediction. See [`results/README.md`](results/README.md) for how to read each file.

## Reproducibility scope

- **Environment.** Use the [dependency specifications](requirements/) for training and feature extraction.
- **Private artifacts.** DAIC-WOZ data, extracted features, Jev outputs and caches, trained checkpoints, and participant-level predictions are not included. The experiment scripts expect them and will not run without them.
- **Jev access.** The experiments used `jev-1.13.0` under the interface recorded in [`jev_interface_contract.json`](experiments/jev_router/jev_interface_contract.json). Availability and behaviour of that version are outside this repository.

Details are in [`docs/LIMITATIONS_AND_PROVENANCE.md`](docs/LIMITATIONS_AND_PROVENANCE.md).

## Documentation

- [`docs/METHOD_MAP.md`](docs/METHOD_MAP.md): method stage to code, protocol, test, and result.
- [`docs/COMPARISONS.md`](docs/COMPARISONS.md): research questions, weighting conditions, factors, contrasts.
- [`docs/DATA_ACCESS.md`](docs/DATA_ACCESS.md): data access, participant splits, inputs.
- [`docs/LIMITATIONS_AND_PROVENANCE.md`](docs/LIMITATIONS_AND_PROVENANCE.md): limitations of the study and of this repository.
- [`results/README.md`](results/README.md): result files and how to read them.

## Repository contents

| Path | Contents |
|---|---|
| [`experiments/jev_router/development_study/`](experiments/jev_router/development_study/) | Development-stage study: record descriptors, Jev judgments, weighting placements, evaluation, reporting, and [`protocol.json`](experiments/jev_router/development_study/protocol.json) |
| [`experiments/jev_router/serialization_study/`](experiments/jev_router/serialization_study/) | Predictor, Jev adapter, score caching, training entry points, and [`protocol.json`](experiments/jev_router/serialization_study/protocol.json) |
| [`experiments/jev_router/test_evaluation/`](experiments/jev_router/test_evaluation/) | Test-stage preparation, evaluation, reporting, and [`protocol.json`](experiments/jev_router/test_evaluation/protocol.json) |
| [`experiments/jev_router/jev_interface_contract.json`](experiments/jev_router/jev_interface_contract.json) | Jev interface contract used by the experiments |
| [`experiments/predictor/input_resolution_study/`](experiments/predictor/input_resolution_study/) | Input-resolution study for the predictor |
| [`results/test_evaluation/test_summary.json`](results/test_evaluation/test_summary.json) | Machine-readable summary of the test evaluation |
| [`results/test_evaluation/test_results_by_condition.csv`](results/test_evaluation/test_results_by_condition.csv) | Machine-readable test results table |
| [Performance table](results/tables/performance_en.tex) | Manuscript table `tab:results`: development and test performance, 20 configurations |
| [Paired-contrast table](results/tables/paired_contrasts_en.tex) | Manuscript table `tab:contrasts`: 11 paired test Macro-F1 contrasts |
| [Diagnostics table](results/tables/weight_exchange_diagnostics_en.tex) | Manuscript table `tab:diagnostics`: weight-exchange diagnostics |
| [`demo/weighting.py`](demo/weighting.py) | Synthetic worked example of the score-to-multiplier conversion |
| [`tests/`](tests/) | Unit tests for descriptors, judgments, and the weighting example |
| [`requirements/`](requirements/) | Dependency records of the historical environment |

## Citation

```bibtex
@unpublished{chun2026jev,
  title  = {Jev-Guided Modality Weighting from Multimodal Observation Descriptions for Depression Detection},
  author = {Chun, Je-Oh and Lee, Sang-Woong},
  note   = {Manuscript, ICNGC 2026},
  year   = {2026}
}
```

Machine-readable author metadata is available in [CITATION.cff](CITATION.cff).

## License

No license has been specified for this repository. DAIC-WOZ and Jev are governed by their own terms.
