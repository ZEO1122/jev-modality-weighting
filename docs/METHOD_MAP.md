# Method map

Each stage of the method in *Jev-Guided Modality Weighting from Multimodal Observation Descriptions for Depression Detection*, with the code, protocol file, test, and result that correspond to it.

Code directories:

- `development_study` = [`../experiments/jev_router/development_study/`](../experiments/jev_router/development_study/)
- `serialization_study` = [`../experiments/jev_router/serialization_study/`](../experiments/jev_router/serialization_study/)
- `test_evaluation` = [`../experiments/jev_router/test_evaluation/`](../experiments/jev_router/test_evaluation/)

## Pipeline at a glance

```
interview response
  -> observation records (text, audio, visual)        descriptors
  -> Jev assessment per response and modality         judgments, evidence, cache
  -> scores -> multipliers (Eq. 1, neutral fallback)   jev_adapter, cache_scores
  -> multipliers applied at Location 1 or 2            placements, model
  -> predictor training, five paired seeds             experiment, launch
  -> evaluation, contrasts, diagnostics                evaluate, report
```

## Stage-by-stage map

| # | Method stage | Manuscript | Code | Test or check | Result |
|---|---|---|---|---|---|
| 1 | Observation records: Base, + audio windows, + visual bins, Combined | Method; Experimental setup | [`development_study/descriptors.py`](../experiments/jev_router/development_study/descriptors.py), [`test_evaluation/descriptors.py`](../experiments/jev_router/test_evaluation/descriptors.py), [`test_evaluation/serialization.py`](../experiments/jev_router/test_evaluation/serialization.py), [`serialization_study/serialize.py`](../experiments/jev_router/serialization_study/serialize.py) | [`tests/test_jev_v2_descriptors.py`](../tests/test_jev_v2_descriptors.py) | Record-content rows of `tab:results` |
| 2 | Jev assessment: interpretability scoring, relevance scoring, pairwise comparison; sufficiency (Noul) check | Subsection *What Jev Assesses and How Scores Become Weights* | [`development_study/judgments.py`](../experiments/jev_router/development_study/judgments.py), [`development_study/evidence.py`](../experiments/jev_router/development_study/evidence.py), [`development_study/evidence_schema.json`](../experiments/jev_router/development_study/evidence_schema.json), [`jev_interface_contract.json`](../experiments/jev_router/jev_interface_contract.json) | [`tests/test_jev_v2_judgments.py`](../tests/test_jev_v2_judgments.py) | Protocol rows of `tab:results` |
| 3 | Caching of Jev outputs and scores | Experimental setup | [`development_study/cache.py`](../experiments/jev_router/development_study/cache.py), [`test_evaluation/cache.py`](../experiments/jev_router/test_evaluation/cache.py), [`serialization_study/cache_scores.py`](../experiments/jev_router/serialization_study/cache_scores.py), [`serialization_study/sidecar.py`](../experiments/jev_router/serialization_study/sidecar.py) | none in this repository | Caches are private artifacts |
| 4 | Score to multiplier: Eq. (1), neutral fallback, pairwise allocation | Same subsection, Eq. (1) | [`serialization_study/jev_adapter.py`](../experiments/jev_router/serialization_study/jev_adapter.py); synthetic example in [`demo/weighting.py`](../demo/weighting.py) | [`tests/test_weighting.py`](../tests/test_weighting.py) | Case-study weights 1.34, 0.98, 0.68 |
| 5 | Weighting location: Location 1 (query-slot attention row, block 2) or Location 2 (final representation) | Method | [`development_study/placements.py`](../experiments/jev_router/development_study/placements.py), [`serialization_study/model.py`](../experiments/jev_router/serialization_study/model.py) | [`development_study/baseline_parity.py`](../experiments/jev_router/development_study/baseline_parity.py) | Base (query row) and Base (final representation) rows of `tab:results` |
| 6 | Predictor and its numerical inputs | Method; Experimental setup | [`serialization_study/model.py`](../experiments/jev_router/serialization_study/model.py); input-resolution study in [`prepare.py`](../experiments/predictor/input_resolution_study/prepare.py) and [`experiment.py`](../experiments/predictor/input_resolution_study/experiment.py) | [`serialization_study/verify_preflight.py`](../experiments/jev_router/serialization_study/verify_preflight.py) | No adjustment rows of `tab:results` |
| 7 | Weighting conditions: No adjustment, Learned gate, Global mean, Question mean, Response-specific Jev | Experimental setup | [`development_study/registry.py`](../experiments/jev_router/development_study/registry.py), [`development_study/inventory.py`](../experiments/jev_router/development_study/inventory.py), [`development_study/common.py`](../experiments/jev_router/development_study/common.py) | none in this repository | Condition identifiers in [`COMPARISONS.md`](COMPARISONS.md) |
| 8 | Training runs: 20 configurations, five paired seeds | Experimental setup | [`development_study/experiment.py`](../experiments/jev_router/development_study/experiment.py), [`development_study/launch.py`](../experiments/jev_router/development_study/launch.py), [`serialization_study/experiment.py`](../experiments/jev_router/serialization_study/experiment.py), [`serialization_study/launch.py`](../experiments/jev_router/serialization_study/launch.py) | Protocol files, below | Checkpoints are private artifacts |
| 9 | Development evaluation | Results | [`development_study/evaluate.py`](../experiments/jev_router/development_study/evaluate.py), [`development_study/report.py`](../experiments/jev_router/development_study/report.py), [`serialization_study/evaluate.py`](../experiments/jev_router/serialization_study/evaluate.py) | none in this repository | Development columns of the [performance table](../results/tables/performance_en.tex) |
| 10 | Test evaluation, paired contrasts, weight-exchange diagnostic | Results | [`test_evaluation/prepare.py`](../experiments/jev_router/test_evaluation/prepare.py), [`test_evaluation/evaluate.py`](../experiments/jev_router/test_evaluation/evaluate.py), [`test_evaluation/report.py`](../experiments/jev_router/test_evaluation/report.py), [`test_evaluation/launch.py`](../experiments/jev_router/test_evaluation/launch.py), [`test_evaluation/common.py`](../experiments/jev_router/test_evaluation/common.py) | none in this repository | [`test_summary.json`](../results/test_evaluation/test_summary.json), [`test_results_by_condition.csv`](../results/test_evaluation/test_results_by_condition.csv), [paired-contrast table](../results/tables/paired_contrasts_en.tex), [diagnostics table](../results/tables/weight_exchange_diagnostics_en.tex) |

## Protocol files

Each experiment directory carries the configuration it was run with.

| Stage | Protocol file |
|---|---|
| Development study | [`development_study/protocol.json`](../experiments/jev_router/development_study/protocol.json) |
| Predictor with Jev adapter | [`serialization_study/protocol.json`](../experiments/jev_router/serialization_study/protocol.json) |
| Test evaluation | [`test_evaluation/protocol.json`](../experiments/jev_router/test_evaluation/protocol.json) |
| Jev interface | [`jev_interface_contract.json`](../experiments/jev_router/jev_interface_contract.json) |

## Splits and evaluation

| Item | Value |
|---|---|
| Dataset | DAIC-WOZ; see [`DATA_ACCESS.md`](DATA_ACCESS.md) |
| Development participants | 32 |
| Test participants | 46 |
| Seeds | Five, paired across configurations |
| Configurations | 20 (100 fits) |
| Reported metrics | Macro-F1, recall, average precision (AP) |
| Aggregation | Mean and sample standard deviation over seeds |
| Contrasts | 11 exploratory differences in test Macro-F1 |
| Intervals | 95% paired bootstrap; participants resampled within class 10,000 times; same resample for every condition and seed; no multiplicity adjustment |
| Diagnostic | Weight vectors exchanged within a participant or across participants answering the same question; 100 permutations per seed, five seeds, 46 participants (23,000 repeated predictions per configuration and mode) |

The average-weight controls (Global mean, Question mean) are computed from eligible, unaugmented training responses, including neutral fallbacks. Questions with fewer than five examples use the global mean.

## What runs without private artifacts

| Component | Runs here | Requirements |
|---|---|---|
| [`demo/weighting.py`](../demo/weighting.py) | Yes | Python 3, standard library |
| [`tests/`](../tests/) | Yes | Python 3, `numpy` |
| Experiment scripts under [`experiments/`](../experiments/) | No | DAIC-WOZ, Jev outputs, checkpoints, and the historical environment in [`requirements/`](../requirements/) |

See [`LIMITATIONS_AND_PROVENANCE.md`](LIMITATIONS_AND_PROVENANCE.md) for the reasons.
