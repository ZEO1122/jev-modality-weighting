# Published aggregate results

The three `.tex` files in this directory are the original English result tables of the manuscript, included verbatim with their original filenames. They are the only place in this repository where results of the paper appear in full. Nothing in `demo/` or `tests/` produces, checks, or depends on them.

| File | LaTeX label | Content |
|---|---|---|
| `performance_en_V2_8_Codex.tex` | `tab:results` | Development and test performance for 32 and 46 participants: mean and sample SD over five paired seeds, 20 configurations |
| `contrasts_en_V2_8_Codex.tex` | `tab:contrasts` | Paired test Macro-F1 contrasts and 95% bootstrap intervals, 11 contrasts |
| `diagnostics_en_V2_8_Codex.tex` | `tab:diagnostics` | Weight-exchange diagnostics in fixed models on the test set, seven configurations |

## Reading notes

- Lines starting with `% source condition:` or `% source contrast:` are comments from the original files. They identify the experimental condition behind each row; `docs/COMPARISONS.md` uses the same identifiers.
- In the performance table, Dev means development, AP means average precision, and Recall is positive-class recall. The bold entry marks the highest mean test Macro-F1.
- The two No adjustment rows are identical because unit multipliers make the two weighting locations equivalent.
- Contrast intervals are exploratory and not adjusted for multiple comparisons.
- Diagnostic values are exchanged-minus-original Macro-F1, mean absolute change in P(y=1), and the percentage of 23,000 repeated predictions whose binary decision changes.

## Typesetting

The files are floats meant to be included with `\input` from the paper. They use column specifications such as `>{\raggedright\arraybackslash}p{...}`, which need the `array` package, and `table*` assumes a two-column document class. No standalone wrapper is provided here.

## Use

These tables are aggregate summaries only. They contain no participant-level data. Cite the manuscript, not this repository, when referring to them.
