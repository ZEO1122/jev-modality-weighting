# Limitations and provenance

Limitations of the study *Jev-Guided Modality Weighting from Multimodal Observation Descriptions for Depression Detection* (Je-Oh Chun and Sang-Woong Lee, Gachon University; ICNGC 2026 manuscript) and of this repository, and the origin of the released artifacts.

## Limitations of the study

- **Small evaluation sets.** 32 development and 46 test participants. Differences of a few hundredths in Macro-F1 correspond to very few participants.
- **Exploratory contrasts.** The 11 paired contrasts in the [paired-contrast table](../results/tables/paired_contrasts_en.tex) are exploratory. All 11 bootstrap intervals include zero and none is adjusted for multiple comparisons.
- **Missing direct contrast.** The comparison between the best Jev condition and No adjustment is not among the 11 contrasts.
- **Inconsistent advantage.** The Jev condition with the highest mean test Macro-F1 (0.6928) has lower test AP (0.6056) than No adjustment (0.6195) and the corresponding learned gate (0.6293).
- **Small effect of response-specific weights on fitted models.** Exchanging weight vectors changes mean Macro-F1 by at most 0.0046 in absolute value, and the largest decision-change rate is about 1.73% ([diagnostics table](../results/tables/weight_exchange_diagnostics_en.tex)).
- **Single dataset.** All experiments use DAIC-WOZ. Generalization to other interview protocols, languages, or populations was not tested.
- **Screening labels.** Labels come from a screening questionnaire and are not clinical diagnoses. The models are not diagnostic tools.
- **One Jev version.** Weights come from `jev-1.13.0` without fine-tuning. Other versions may give different assessments.
- **Learned-gate comparison.** The learned gate matches the input information given to Jev, not model capacity or pretraining.

## Limitations of the repository

### Historical environment

The experiments were run in a specific past software and hardware environment. The files in [`requirements/`](../requirements/) record that environment:

| File | Purpose |
|---|---|
| [`hique-conda.yml`](../requirements/hique-conda.yml) | Conda environment for the predictor |
| [`hique-notebook.txt`](../requirements/hique-notebook.txt), [`hique-notebook-lock.txt`](../requirements/hique-notebook-lock.txt) | Notebook environment and its lock file |
| [`hique-author-constraints.txt`](../requirements/hique-author-constraints.txt) | Version constraints for the predictor code |
| [`features.txt`](../requirements/features.txt) | Feature-extraction dependencies |
| [`training.txt`](../requirements/training.txt) | Training dependencies |

These files are records. Package indexes, drivers, and hardware change, so installing from them today may fail or yield different versions. The code is published as it was run and has not been ported to a current environment.

### Private artifacts

The following are required by the experiment scripts and are not included:

| Artifact | Reason for exclusion |
|---|---|
| DAIC-WOZ recordings, transcripts, and features | Distributed only by the official distributor under its own agreement |
| Observation records derived from participants | Derived from restricted data |
| Jev outputs and caches | Derived from restricted data; depend on `jev-1.13.0` |
| Trained checkpoints (100 fits) | Trained on restricted data |
| Participant-level predictions and bootstrap resamples | Participant-level information |

Paths and identifiers in the experiment code refer to the original storage layout and will not resolve elsewhere.

### Repeating the experiments

The released aggregates regenerate the manuscript tables. Recomputing those aggregates from interviews would require DAIC-WOZ access, regeneration of the records and Jev outputs with the same Jev version and the interface in [`jev_interface_contract.json`](../experiments/jev_router/jev_interface_contract.json), a compatible environment, and retraining of all configurations. Results of such a rerun may differ from those reported.

## Scope of the synthetic example

[`demo/weighting.py`](../demo/weighting.py) covers one stage of the method: converting Jev scores to modality multipliers.

- Its inputs are hand-written probabilities, not Jev outputs and not derived from any participant.
- Scores are computed as probability-weighted means over the four ordered criterion indices 0 to 3.
- Eligibility and sufficiency (Noul) probabilities are supplied as inputs; the neutral fallback applies when a response is ineligible, any sufficiency probability is below 0.5, or the scoring denominator is zero.
- The pairwise case allocates preference probability plus half of the equal-relevance and insufficient-information probabilities, averaged over both presentation orders.
- Applying Eq. (1) to the rounded case-study scores from the manuscript (2.30, 1.69, 1.16) yields 1.34, 0.98, 0.68. The scores are copied from the manuscript, so this checks the equation, not the scores.

It is independent of the experiment code and its outputs are not experimental results.

## Provenance

- The code and protocol files under [`experiments/`](../experiments/) are published as run, including the Jev interface contract [`jev_interface_contract.json`](../experiments/jev_router/jev_interface_contract.json).
- [`test_summary.json`](../results/test_evaluation/test_summary.json) and [`test_results_by_condition.csv`](../results/test_evaluation/test_results_by_condition.csv) are output of the test evaluation.
- The [performance](../results/tables/performance_en.tex), [paired-contrast](../results/tables/paired_contrasts_en.tex), and [diagnostics](../results/tables/weight_exchange_diagnostics_en.tex) tables are the English LaTeX floats of the manuscript.
- [`assets/framework.png`](../assets/framework.png) is the framework figure of the manuscript.
- [`demo/weighting.py`](../demo/weighting.py) and [`tests/test_weighting.py`](../tests/test_weighting.py) were written for this repository. [`tests/test_jev_v2_descriptors.py`](../tests/test_jev_v2_descriptors.py) and [`tests/test_jev_v2_judgments.py`](../tests/test_jev_v2_judgments.py) are unit tests of the development-stage code.

The original private runs bind checkpoints and inputs to source-file hashes. Use the original run snapshot to validate those artifacts. The released aggregate files retain their original condition identifiers and source hashes.
