#!/usr/bin/env python3
"""Render bilingual V2_8_Codex tables from frozen development and test evaluation aggregates.

No training, inference, participant-level processing, or new statistical analysis.
Table definitions and evaluation details are provided in the manuscript body.
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import argparse
import json
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"

GROUPS = [
    ("Base (query row)", "기본 (Query 행)", [
        "P_QUERY_UNIFORM", "P_QUERY_LEARNED", "P_QUERY_GLOBAL_MEAN", "P_QUERY_JEV"]),
    ("Base (final representation)", "기본 (최종 표현)", [
        "P_FINAL_UNIFORM", "P_FINAL_LEARNED", "P_FINAL_GLOBAL_MEAN", "P_FINAL_JEV"]),
    ("+ Audio windows", "+ 음성 시간 구간", [
        "S_EA_LEARNED", "S_EA_JEV"]),
    ("+ Visual bins", "+ 시각 시간 구간", [
        "S_EV_LEARNED", "S_EV_JEV"]),
    ("Combined (interpretability)", "결합 (해석가능성)", [
        "S_EAV_LEARNED", "S_EAV_GLOBAL_MEAN", "S_EAV_SLOT_MEAN", "S_EAV_JEV"]),
    ("Combined (relevance)", "결합 (관련성)", [
        "J_EAV_Q1"]),
    ("Combined (pairwise)", "결합 (쌍별 비교)", [
        "J_EAV_Q2_GLOBAL_MEAN", "J_EAV_Q2_SLOT_MEAN", "J_EAV_Q2"]),
]

WEIGHTING = {
    "uniform": ("No adjustment", "추가 조정 없음"),
    "learned": ("Learned gate", "학습형 게이트"),
    "global_mean": ("Global mean", "전체 평균"),
    "slot_mean": ("Question mean", "질문별 평균"),
    "jev": ("Response-specific Jev", "응답별 Jev"),
}

CONTRAST_SPEC = [
    ("jev_v2/placement_effect_on_jev_advantage", "Placement effect on Jev$-$gate difference", "적용 위치에 따른 Jev$-$게이트 차이의 변화"),
    ("jev_v2/audio_evidence", "Audio extension $-$ Base", "음성 확장 $-$ 기본"),
    ("jev_v2/visual_evidence", "Visual extension $-$ Base", "시각 확장 $-$ 기본"),
    ("jev_v2/joint_evidence", "Both extensions $-$ Base", "두 관측 확장 $-$ 기본"),
    ("jev_v2/rich_evidence_jev_vs_learning", "Combined: Jev $-$ Learned gate", "결합: Jev $-$ 학습형 게이트"),
    ("jev_v2/judgment_target", "Combined: Relevance $-$ Interpretability", "결합: 관련성 $-$ 해석 가능성"),
    ("jev_v2/comparative_decision_protocol", "Combined: Pairwise $-$ Relevance", "결합: 쌍별 비교 $-$ 관련성"),
    ("jev_v2/S_EAV_JEV_minus_S_EAV_GLOBAL_MEAN", "Interpretability: Jev $-$ Global mean", "해석 가능성: Jev $-$ 전체 평균"),
    ("jev_v2/S_EAV_JEV_minus_S_EAV_SLOT_MEAN", "Interpretability: Jev $-$ Question mean", "해석 가능성: Jev $-$ 질문별 평균"),
    ("jev_v2/J_EAV_Q2_minus_J_EAV_Q2_GLOBAL_MEAN", "Pairwise: Jev $-$ Global mean", "쌍별 비교: Jev $-$ 전체 평균"),
    ("jev_v2/J_EAV_Q2_minus_J_EAV_Q2_SLOT_MEAN", "Pairwise: Jev $-$ Question mean", "쌍별 비교: Jev $-$ 질문별 평균"),
]

DIAGNOSTIC_IDS = [
    "P_QUERY_JEV", "P_FINAL_JEV", "S_EA_JEV", "S_EV_JEV",
    "S_EAV_JEV", "J_EAV_Q1", "J_EAV_Q2"
]


def signed(value: float) -> str:
    return f"{float(value):+.4f}" if abs(float(value)) > 1e-12 else "0.0000"


def percentage(value: float) -> str:
    return str((Decimal(str(value)) * 100).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def performance_table(dev_conds: dict, test_conds: dict, lang: str) -> str:
    ko = lang == "ko"
    idx = int(ko)
    caption = (
        "개발 참가자 32명 및 테스트 참가자 46명의 성능: 대응 시드 5개의 평균 $\\pm$ 표본 표준편차"
        if ko else
        "Development and test performance for 32 and 46 participants, respectively: mean $\\pm$ sample SD over five paired seeds"
    )
    header = (
        r"설명 / Jev 프로토콜 & 가중치 방식 & Dev Macro-F1 $\uparrow$ & Test Macro-F1 $\uparrow$ & Test 우울 재현율 $\uparrow$ & Test AP $\uparrow$ \\"
        if ko else
        r"Description / Jev protocol & Weighting & Dev Macro-F1 $\uparrow$ & Test Macro-F1 $\uparrow$ & Test Recall $\uparrow$ & Test AP $\uparrow$ \\"
    )
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        "\\caption{" + caption + "}",
        r"\label{tab:results}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.0}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}>{\raggedright\arraybackslash}p{.22\textwidth}>{\raggedright\arraybackslash}p{.17\textwidth}cccc@{}}",
        r"\hline",
        header,
        r"\hline",
    ]
    for g_idx, group in enumerate(GROUPS):
        if g_idx:
            lines.append(r"\hline")
        for r_idx, cid in enumerate(group[2]):
            dc = dev_conds[cid]
            tc = test_conds["jev_v2/" + cid]
            label = (group[1] if ko else group[0]) if r_idx == 0 else ""
            weight = WEIGHTING[dc["definition"]["gate"]][idx]
            dev_f1 = f"${dc['dev']['macro_f1']['mean']:.4f}\\pm{dc['dev']['macro_f1']['sample_sd']:.4f}$"
            test_f1 = f"${tc['test']['macro_f1']['mean']:.4f}\\pm{tc['test']['macro_f1']['sample_sd']:.4f}$"
            test_rec = f"${tc['test']['sensitivity']['mean']:.4f}\\pm{tc['test']['sensitivity']['sample_sd']:.4f}$"
            test_ap = f"${tc['test']['average_precision']['mean']:.4f}\\pm{tc['test']['average_precision']['sample_sd']:.4f}$"
            if cid == "S_EAV_JEV":
                test_f1 = r"\mathbf{" + test_f1.strip("$") + "}"
                test_f1 = "$" + test_f1 + "$"
            lines.append("% source condition: " + cid)
            lines.append(" & ".join([label, weight, dev_f1, test_f1, test_rec, test_ap]) + r" \\")
    lines += [
        r"\hline",
        r"\end{tabular*}",
        r"\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def contrasts_table(test_contrasts: dict, lang: str) -> str:
    ko = lang == "ko"
    caption = (
        "테스트 집합에서의 주요 대응 Macro-F1 차이와 95\\% 부트스트랩 신뢰구간"
        if ko else
        "Paired test Macro-F1 contrasts and 95\\% bootstrap intervals"
    )
    lines = [
        r"\begin{table}[!t]",
        r"\centering",
        "\\caption{" + caption + "}",
        r"\label{tab:contrasts}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\renewcommand{\arraystretch}{1.0}",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{.48\columnwidth}rr}",
        r"\hline",
        (r"비교 조건 & $\Delta$Macro-F1 & 95\% 구간 \\" if ko else
         r"Contrast & $\Delta$Macro-F1 & 95\% interval \\"),
        r"\hline",
    ]
    for cid, en_label, ko_label in CONTRAST_SPEC:
        row = test_contrasts[cid]
        label = ko_label if ko else en_label
        ci = row["participant_bootstrap_95ci"]
        lines.append("% source contrast: " + cid)
        lines.append(f"{label} & ${signed(row['mean_difference'])}$ & $[{signed(ci[0])}, {signed(ci[1])}]$" + r" \\")
    lines += [
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def diagnostics_table(test_diags: list, lang: str) -> str:
    ko = lang == "ko"
    lookup = {(row["condition_id"], row["mode"]): row for row in test_diags}
    labels = {cid: (group[1] if ko else group[0]) for group in GROUPS for cid in group[2]}
    caption = (
        "고정된 학습 체크포인트에서 테스트 집합의 응답별 Jev 가중치를 재배정했을 때의 성능 및 예측 변화"
        if ko else
        "Weight-exchange diagnostics in fixed models on the test set"
    )
    groups = (
        r"관측 / 평가 & \multicolumn{3}{c}{참가자 내 응답 간 교환} & \multicolumn{3}{c}{동일 질문의 참가자 간 교환} \\"
        if ko else
        r"Observation / assessment & \multicolumn{3}{c}{Within participant} & \multicolumn{3}{c}{Same question across participants} \\"
    )
    metric_header = (
        r"$\Delta$Macro-F1 & 평균 $|\Delta p|$ & \shortstack{예측 변경\\(\%)}"
        if ko else
        r"$\Delta$Macro-F1 & Mean $|\Delta p|$ & \shortstack{Prediction\\changes (\%)}"
    )
    lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        "\\caption{" + caption + "}",
        r"\label{tab:diagnostics}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\renewcommand{\arraystretch}{1.0}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}>{\raggedright\arraybackslash}p{.27\textwidth}rrrrrr@{}}",
        r"\hline",
        groups,
        r"\cline{2-4}\cline{5-7}",
        " & " + metric_header + " & " + metric_header + r" \\",
        r"\hline",
    ]
    for cid in DIAGNOSTIC_IDS:
        cells = [labels[cid]]
        for mode in ("QA", "TOPIC"):
            row = lookup["jev_v2/" + cid, mode]
            cells += [
                f"${signed(row['mean_macro_f1_delta_from_clean'])}$",
                f"${float(row['mean_absolute_probability_change']):.5f}$",
                f"${percentage(row['label_flip_fraction'])}$",
            ]
        lines.append("% source condition: " + cid)
        lines.append(" & ".join(cells) + r" \\")
    lines += [
        r"\hline",
        r"\end{tabular*}",
        r"\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Rebuild the manuscript tables from released aggregates.")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dev_payload = json.loads((RESULTS / "jev_v2/results_20_conditions.json").read_text())
    test_payload = json.loads((RESULTS / "test_evaluation/public_summary.json").read_text())

    dev_conds = {row["condition"]: row for row in dev_payload["conditions"]}
    test_conds = {row["condition_id"]: row for row in test_payload["conditions"]}
    test_contrasts = {row["contrast_id"]: row for row in test_payload["contrasts"]}
    test_diags = test_payload["diagnostics"]

    ordered_ids = [cid for group in GROUPS for cid in group[2]]
    assert len(ordered_ids) == len(set(ordered_ids)) == len(dev_conds) == 20
    for cid in ordered_ids:
        tc = test_conds["jev_v2/" + cid]
        assert math.isclose(dev_conds[cid]["dev"]["macro_f1"]["mean"],
                            tc["dev_macro_f1"]["mean"], abs_tol=1e-12)

    for lang in ("en", "ko"):
        (args.output / f"performance_{lang}_V2_8_Codex.tex").write_text(
            performance_table(dev_conds, test_conds, lang), encoding="utf-8")
        (args.output / f"contrasts_{lang}_V2_8_Codex.tex").write_text(
            contrasts_table(test_contrasts, lang), encoding="utf-8")
        (args.output / f"diagnostics_{lang}_V2_8_Codex.tex").write_text(
            diagnostics_table(test_diags, lang), encoding="utf-8")

    print("Verified and rendered V2_8_Codex tables (20 conditions, 11 test contrasts, 14 test diagnostics) in EN and KO.")


if __name__ == "__main__":
    main()
