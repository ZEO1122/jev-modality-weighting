# Limitations and provenance

## Limitations of the study, as stated in or following directly from the manuscript

- **Small evaluation sets.** Performance is reported for 32 development and 46 test participants, with 11 and 14 positive labels.
- **No consistent advantage.** The manuscript states that Jev weighting has the highest mean test Macro-F1 in one evaluated setting, and that the advantage is not consistent across metrics or configurations.
- **Exploratory intervals.** All 11 paired bootstrap intervals include zero, and they are not adjusted for multiple comparisons. The comparison of the best Jev condition with No adjustment is not among the reported contrasts.
- **Seed variation.** Entries are means and sample standard deviations over five separately evaluated models, not an ensemble.
- **Capacity and pretraining are not matched.** The learned gate receives the same records as Jev, so the comparison matches input information but not model capacity or pretraining.
- **Weight pairing has little effect on fitted models.** In the exchange diagnostic, predictions change little when weight vectors are exchanged.
- **Development and test can disagree.** For example, on Base interpretability, Location 2 has the higher development Macro-F1 and Location 1 the higher test Macro-F1.
- **Case study is illustrative.** Participant-level predictions aggregate all 85 slots in separately trained models and do not isolate the causal effect of weighting one response.
- **Record descriptions are not clinical norms.** Low, typical, and high marks summarize the training distribution.
- **Labels and scope.** Labels are PHQ-8 screening labels from a single corpus. Nothing here supports clinical use.
- **Design choices that affect interpretation.** Unanswered slots are not masked in attention or pooling, and Location 1 scales an attention row without renormalization.

## Limitations of this repository

- It does not reproduce the paper end to end, and no claim of reproduction is made.
- It contains no DAIC-WOZ data, no features, no observation records or templates, no Jev prompts or outputs, no predictor, and no training or evaluation code.
- The demo covers the score-to-multiplier arithmetic only. Its inputs are hand-written.
- The result tables are static copies. Nothing in this repository regenerates or verifies them.
- The tables need the LaTeX preamble of the paper (for example the `array` package) to compile.

## Assumptions made by the demo

These are readings of the manuscript text by the authors of this repository. They are not specifications of Jev or of the experiment code.

1. One pairwise comparison is represented as four probabilities that sum to one: prefer the first-presented modality, prefer the second, equal relevance, and insufficient information.
2. Averaging over presentation orders is an unweighted mean of the two orders.
3. The eligibility and sufficiency fallback is applied to the pairwise protocol in the same way as to scoring. The zero-denominator condition applies to scoring only.
4. Below 0.5 is read strictly, so a sufficiency probability of exactly 0.5 does not trigger the fallback.
5. Inputs are validated (probabilities sum to one, scores in [0, 3]); the manuscript does not describe input validation.

## Provenance

| Artifact | Source | Modified? |
|---|---|---|
| `results/performance_en_V2_8_Codex.tex` | Manuscript float, original filename | No, verbatim |
| `results/contrasts_en_V2_8_Codex.tex` | Manuscript float, original filename | No, verbatim |
| `results/diagnostics_en_V2_8_Codex.tex` | Manuscript float, original filename | No, verbatim |
| `docs/*.md`, `README.md`, `results/README.md` | Written for this repository from manuscript sections `03_method_V2_8_Codex.tex`, `04_experimental_setup_V2_8_Codex.tex`, `05_results_V2_8_Codex.tex` | Paraphrase and summary |
| `demo/weighting.py`, `tests/test_weighting.py` | Written for this repository | Original |
| Case-study values in the demo (scores 2.30, 1.69, 1.16; sufficiency 0.87, 0.73, 0.69; weights 1.34, 0.98, 0.68) | Quoted from the manuscript Results text | Copied as rounded there |
| All other numbers in the demo | Invented for illustration | Synthetic |

External components named by the manuscript and not included here: DAIC-WOZ, `jev-1.13.0`, RoBERTa, openSMILE with eGeMAPSv02, OpenFace, and the HiQuE predictor from which the common predictor is derived.

The repository layout was modelled on two public repositories named by the maintainers. Nothing was copied from them.

## Status statements this repository does not make

- No DOI is assigned or implied.
- No license is granted; none has been specified.
- No statement is made about peer review, acceptance, or publication.
- No new scores are reported.

Related examples: [participant-level evaluation](https://github.com/Nesma876/Multimodal-Depression-Screening-Text-Facial-Behavior-and-Prosodic-Fusion) and [preprocessing and evaluation](https://github.com/JALLAGLAG/lightweight-depression-detection-3d-landmarks).
