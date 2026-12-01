# Method to preprocessing and evaluation map

Each row links a method step of the manuscript to the preprocessing it depends on, where it is evaluated, and what this repository provides. Coverage is deliberately narrow: only the score-to-multiplier arithmetic is implemented here.

| # | Method step (manuscript) | Preprocessing and inputs | Evaluation in the paper | In this repository |
|---|---|---|---|---|
| 1 | Map each interview to 85 question slots | Select one response per question; last valid response for repeats; follow-ups use the root question's position ID | All tables (shared by every configuration) | Described in `DATA_ACCESS.md` only |
| 2 | Encode numerical features | RoBERTa first-token (768), eGeMAPSv02 (88), landmark statistics (272); zero inputs for empty slots | All tables | Described in `DATA_ACCESS.md` only |
| 3 | Build Base observation records | Script fills text templates with question, transcript, named measurements and units, coverage, and interpretation limits; marks measurements low, typical, or high from the 25th and 75th percentiles of unaugmented training observations | Rows labelled Base | Not included |
| 4 | Extend records | Audio: up to three first, middle, and last windows of 0.5 to 2.0 seconds of contiguous audio. Visual: action units and head pose over three equal portions of cumulative response time | Rows + Audio windows, + Visual bins, Combined; extension contrasts | Not included |
| 5 | Jev assessment | `jev-1.13.0` without fine-tuning receives the record only (no raw audio or video, labels, or predictor outputs) | Rows labelled Response-specific Jev and the mean controls | Not included; the demo uses hand-written probabilities instead |
| 6 | Score from criterion probabilities | Four ordered criteria indexed 0 to 3; score is the probability-weighted mean | Interpretability and relevance rows | **`demo/weighting.py`: `expected_score`** |
| 7 | Eq. (1): scores to multipliers | Three scores per slot | Interpretability and relevance rows | **`demo/weighting.py`: `scores_to_multipliers`** |
| 8 | Sufficiency gate and neutral fallback | Noul probability per source; threshold 0.5; ineligible responses; zero denominator | All Jev-derived rows | **`demo/weighting.py`: `gated_score_multipliers`, `gated_pairwise_multipliers`** |
| 9 | Pairwise comparison | Each modality pair in both presentation orders | Rows Combined (pairwise); contrast Pairwise minus Relevance | **`demo/weighting.py`: `pairwise_multipliers`** (see assumptions) |
| 10 | Global-mean and question-mean controls | Averages over eligible, unaugmented training responses; fewer than five examples falls back to the global mean | Global mean and Question mean rows; RQ2 contrasts | Described in `COMPARISONS.md` only |
| 11 | Learned gate | Frozen RoBERTa vectors of the same records; 32-unit ReLU layer; 3 x softmax | Learned gate rows; Jev minus Learned gate contrast | Described in `COMPARISONS.md` only |
| 12 | Apply weights at Location 1 or 2 | HiQuE-derived predictor without cross-modal attention; four-dimensional projection per modality | Base (query row) versus Base (final representation); placement contrast | Not included |
| 13 | Pool and classify | Mean over all 85 slots including unanswered ones (no masking), dropout, linear layer, two-class softmax | All tables | Not included |
| 14 | Training | Adam, learning rate 2e-4, 100 epochs, batch size eight, dropout 0.5; seeds 101, 211, 307, 401, 503 with shared initialization, augmentation masks, and batch order; earliest minimum-development-cross-entropy checkpoint | All tables | Not included |
| 15 | Performance measures | Fixed threshold P(y=1) > 0.5; Macro-F1, positive-class recall, average precision; mean and sample SD over five separately evaluated models | `results/performance_en_V2_8_Codex.tex` | Table included verbatim |
| 16 | Paired bootstrap contrasts | 10,000 within-class participant resamples shared across conditions and seeds | `results/contrasts_en_V2_8_Codex.tex` | Table included verbatim |
| 17 | Weight-exchange diagnostic | 100 permutations x five seeds x 46 test participants per configuration and mode | `results/diagnostics_en_V2_8_Codex.tex` | Table included verbatim |

## Demo function reference

| Function | Manuscript statement it implements |
|---|---|
| `expected_score(probabilities)` | The score is the probability-weighted mean of the criterion indices 0 to 3 |
| `scores_to_multipliers(scores)` | Eq. (1); multipliers sum to three for a positive denominator |
| `gated_score_multipliers(scores, sufficiency, eligible)` | Any sufficiency probability below 0.5, an ineligible response, or a zero denominator gives unit multipliers |
| `pairwise_multipliers(comparisons)` | Preference probability plus half of equal-relevance and insufficient-information probabilities, averaged over orders, summed over the two pairs |
| `gated_pairwise_multipliers(comparisons, sufficiency, eligible)` | The same eligibility and sufficiency fallback applied to the pairwise protocol |
