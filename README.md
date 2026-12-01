# Jev-Guided Modality Weighting: unofficial local research companion

Unofficial companion repository for the manuscript

> *Jev-Guided Modality Weighting from Multimodal Observation Descriptions for Depression Detection* (ICNGC 2026)

It contains documentation, the three aggregate result tables of the manuscript (verbatim LaTeX), and a small standard-library Python worked example of one well-defined step of the method: turning Jev scores into modality multipliers.

**What this repository is not.** It is not the experiment code, it does not contain or download DAIC-WOZ, it does not call Jev, and it does not reproduce any number in the paper end to end. The venue is given as named by the maintainers; this repository makes no statement about review or publication status, and it assigns no DOI.

## Contents

| Path | What it is | Origin |
|---|---|---|
| `results/performance_en_V2_8_Codex.tex` | Table `tab:results`: development and test performance, 20 configurations | Manuscript, verbatim |
| `results/contrasts_en_V2_8_Codex.tex` | Table `tab:contrasts`: 11 paired test Macro-F1 contrasts with bootstrap intervals | Manuscript, verbatim |
| `results/diagnostics_en_V2_8_Codex.tex` | Table `tab:diagnostics`: weight-exchange diagnostics | Manuscript, verbatim |
| `results/README.md` | How to read and typeset the tables | This repository |
| `demo/weighting.py` | Synthetic worked example of the score-to-multiplier substep | This repository |
| `tests/test_weighting.py` | `unittest` tests for the demo | This repository |
| `docs/DATA_ACCESS.md` | Data access, participant splits, inputs | Summary of the manuscript |
| `docs/COMPARISONS.md` | The compared configurations and research questions | Summary of the manuscript |
| `docs/METHOD_MAP.md` | Method step to preprocessing and evaluation map | Summary of the manuscript |
| `docs/LIMITATIONS_AND_PROVENANCE.md` | Limitations and provenance of every artifact | This repository |

## Quick start

Requirements: Python 3.8 or newer. No third-party packages and no network access are needed.

```bash
python3 demo/weighting.py
python3 -m unittest discover -s tests -v
```

## The demonstrated substep

The demo implements the arithmetic of the manuscript subsection *What Jev Assesses and How Scores Become Weights*.

1. **Score.** For slot `q` and modality `m` in {T, A, V}, the score `s_q^m` is the probability-weighted mean of the four ordered criterion indices 0 to 3.
2. **Eq. (1).** `g_q^m = 3 * s_q^m / (s_q^T + s_q^A + s_q^V)`. For a positive denominator the three multipliers sum to three, so their average stays at the neutral value one. Each multiplier lies in [0, 3].
3. **Neutral fallback.** All three multipliers become one if the response is ineligible, if any sufficiency (Noul) probability is below 0.5, or if the scoring denominator is zero.
4. **Pairwise protocol.** For each modality pair and each presentation order, a modality receives its preference probability plus half the probabilities of equal relevance and insufficient information. Allocations are averaged over the two orders and summed over the two pairs a modality takes part in. Each multiplier lies in [0, 2] and the three sum to three.

With the hand-written inputs in `demo/weighting.py`, the first synthetic slot has scores T=2.30, A=1.70, V=1.10 and multipliers T=1.3529, A=1.0000, V=0.6471. The synthetic pairwise example gives T=1.4250, A=0.9000, V=0.6750. These are properties of made-up inputs, not findings.

The demo also re-applies Eq. (1) to the rounded case-study scores quoted in the manuscript text (2.30, 1.69, 1.16) and obtains 1.34, 0.98, 0.68, the weights quoted there. This checks the arithmetic of the equation only; the scores are copied from the paper, not recomputed.

Assumptions made by the demo that the manuscript does not spell out are listed in `docs/LIMITATIONS_AND_PROVENANCE.md`.

## Published results versus the demo

| | Published results | Demo |
|---|---|---|
| Location | `results/*.tex` | `demo/`, `tests/` |
| Inputs | DAIC-WOZ interviews, Jev outputs, trained predictors | Hand-written probabilities |
| Produces | Macro-F1, recall, AP, contrasts, diagnostics | Multipliers for synthetic slots |
| Produced by | The manuscript authors | This repository |
| Says anything about depression detection | Yes, within the limits stated in the paper | No |

No number printed by the demo should be compared with, or cited as, a result of the paper.

### What the manuscript tables report

All statements below are taken from the manuscript and its tables; see the files in `results/` for the full values.

- `performance_en_V2_8_Codex.tex`: mean and sample standard deviation over five paired seeds for 32 development and 46 test participants. Combined records with interpretability scoring and response-specific Jev weights have the highest mean test Macro-F1 in the table (0.6928); No adjustment and the corresponding learned gate are at 0.6649 and 0.6711. The manuscript notes that this advantage is not consistent across metrics or configurations; for example, test AP for that Jev condition (0.6056) is below No adjustment (0.6195) and the gate (0.6293).
- `contrasts_en_V2_8_Codex.tex`: 11 exploratory paired test Macro-F1 contrasts with 95% bootstrap intervals. All 11 intervals include zero, the intervals are not adjusted for multiple comparisons, and the direct comparison of the best Jev condition with No adjustment is not among them.
- `diagnostics_en_V2_8_Codex.tex`: exchanging weight vectors within a participant or across participants answering the same question changes fitted-model predictions little (absolute mean Macro-F1 change at most 0.0046, largest decision-change rate about 1.73%).

## Data access

The experiments use DAIC-WOZ, which is not redistributed here and must be requested from its official distributor under its own terms. Splits, exclusions, and input features are summarized in `docs/DATA_ACCESS.md`.

## Method map and comparisons

- `docs/METHOD_MAP.md` maps each method step to its preprocessing, its evaluation, and what this repository covers.
- `docs/COMPARISONS.md` lists the 20 configurations and how they relate to the two research questions.

## Limitations

See `docs/LIMITATIONS_AND_PROVENANCE.md`. In short: small participant counts, exploratory unadjusted intervals that all include zero, a single dataset, screening labels rather than diagnoses, and a companion repository that demonstrates one arithmetic step only.

## Provenance

The documentation was written from the manuscript sections `03_method_V2_8_Codex.tex`, `04_experimental_setup_V2_8_Codex.tex`, and `05_results_V2_8_Codex.tex`. The three tables are the original English LaTeX floats with their original filenames. The organization follows two public repositories named by the maintainers as layout models (data access, participant splits, and comparisons from one; a method to preprocessing and evaluation map from the other). No code, data, or text from those repositories is used, and there is no affiliation with them.

## Citation

Please cite the manuscript by its title and authors as given in the paper itself. This repository does not provide a DOI or a BibTeX entry, because none has been supplied to it.

## License

No license has been specified for this repository. The tables in `results/` belong to the manuscript authors. DAIC-WOZ and Jev are governed by their own terms.
