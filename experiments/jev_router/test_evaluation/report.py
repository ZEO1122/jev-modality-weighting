"""Aggregate-only Korean reporting from completed, saved test evaluations.

No model runtime, individual predictions, transcripts, or provider client is
loaded. The exported JSON is rebuilt from an explicit aggregate-field allowlist.
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import os
from pathlib import Path
import statistics

from .common import OUTPUT, SEEDS, WORKSPACE, canonical, digest, private_output, read_json, write_once

DEV_ROOT = WORKSPACE / '2026 ICNGC/results'
DEV_FILES = {'hique_v10': 'hique_v10/results.json', 'jev_v1': 'jev_v1/results.json',
             'jev_v2': 'jev_v2/results_20_conditions.json'}
LABELS = {
    'hique_v10/LAST': 'HiQuE V10 LAST · cross-modal attention 유지',
    'jev_v1/R0': 'V1 · cross-modal attention 제거 · 균등 가중치',
    'jev_v1/RL_DESC': 'V1 · E0 설명 · 학습형 gate',
    'jev_v1/RJ_DESC': 'V1 · E0 설명 · Jev Q0',
    'jev_v1/HJ_DESC': 'V1 · cross-modal attention 유지 · Jev Q0',
    'jev_v1/RJ_NUM': 'V1 · 수치 직렬화 · Jev Q0',
    'jev_v2/P_QUERY_UNIFORM': 'V2 위치 · attention 행 · 균등',
    'jev_v2/P_QUERY_GLOBAL_MEAN': 'V2 위치 · attention 행 · train 전체 평균',
    'jev_v2/P_QUERY_LEARNED': 'V2 위치 · attention 행 · E0 학습형 gate',
    'jev_v2/P_QUERY_JEV': 'V2 위치 · attention 행 · E0 Jev Q0',
    'jev_v2/P_FINAL_UNIFORM': 'V2 위치 · 최종 표현 · 균등',
    'jev_v2/P_FINAL_GLOBAL_MEAN': 'V2 위치 · 최종 표현 · train 전체 평균',
    'jev_v2/P_FINAL_LEARNED': 'V2 위치 · 최종 표현 · E0 학습형 gate',
    'jev_v2/P_FINAL_JEV': 'V2 위치 · 최종 표현 · E0 Jev Q0',
    'jev_v2/S_EA_LEARNED': 'V2 직렬화 · EA · 학습형 gate',
    'jev_v2/S_EA_JEV': 'V2 직렬화 · EA · Jev Q0',
    'jev_v2/S_EV_LEARNED': 'V2 직렬화 · EV · 학습형 gate',
    'jev_v2/S_EV_JEV': 'V2 직렬화 · EV · Jev Q0',
    'jev_v2/S_EAV_LEARNED': 'V2 직렬화 · EAV · 학습형 gate',
    'jev_v2/S_EAV_JEV': 'V2 직렬화 · EAV · Jev Q0',
    'jev_v2/S_EAV_GLOBAL_MEAN': 'V2 직렬화 · EAV Q0 · train 전체 평균',
    'jev_v2/S_EAV_SLOT_MEAN': 'V2 직렬화 · EAV Q0 · train 질문별 평균',
    'jev_v2/J_EAV_Q1': 'V2 판단 · EAV · Jev Q1',
    'jev_v2/J_EAV_Q2': 'V2 판단 · EAV · Jev Q2',
    'jev_v2/J_EAV_Q2_GLOBAL_MEAN': 'V2 판단 · EAV Q2 · train 전체 평균',
    'jev_v2/J_EAV_Q2_SLOT_MEAN': 'V2 판단 · EAV Q2 · train 질문별 평균',
}
GROUPS = (
    ('HiQuE Baseline', tuple(list(LABELS)[:1])),
    ('Jev V1: 첫 구현', tuple(list(LABELS)[1:6])),
    ('Jev V2: 가중치 적용 위치', tuple(list(LABELS)[6:14])),
    ('Jev V2: 직렬화 정보', tuple(list(LABELS)[14:22])),
    ('Jev V2: 판단 방식', tuple(list(LABELS)[22:])),
)
UNAVAILABLE = ('C_LEARNED', 'C_JEV_Q2', 'C_GLOBAL_MEAN_Q2', 'C_SLOT_MEAN_Q2')
DIAGNOSTIC_IDS = ('jev_v1/RJ_DESC', 'jev_v2/P_QUERY_JEV', 'jev_v2/P_FINAL_JEV',
                  'jev_v2/S_EA_JEV', 'jev_v2/S_EV_JEV', 'jev_v2/S_EAV_JEV',
                  'jev_v2/J_EAV_Q1', 'jev_v2/J_EAV_Q2')
METRICS = ('macro_f1', 'sensitivity', 'specificity', 'average_precision', 'positive_f1',
           'accuracy', 'auroc', 'macro_precision', 'macro_recall', 'weighted_f1',
           'weighted_precision', 'weighted_recall', 'gmean', 'brier_score', 'categorical_cross_entropy')
CONTRAST_LABELS = {
    'jev_v1/RJ_DESC_minus_R0': 'V1 Jev 설명 − 균등',
    'jev_v1/RJ_DESC_minus_RJ_NUM': 'V1 Jev 설명 − 수치 직렬화',
    'jev_v1/RJ_DESC_minus_RL_DESC': 'V1 Jev 설명 − 학습형 gate',
    'jev_v2/placement_effect_on_jev_advantage': '(최종 표현 Jev−학습형) − (attention 행 Jev−학습형)',
    'jev_v2/audio_evidence': '음성 시간 정보 추가: EA Jev − E0 Jev',
    'jev_v2/visual_evidence': '시각 시간 정보 추가: EV Jev − E0 Jev',
    'jev_v2/joint_evidence': '음성·시각 추가: EAV Jev − E0 Jev',
    'jev_v2/rich_evidence_jev_vs_learning': 'EAV Jev Q0 − EAV 학습형 gate',
    'jev_v2/judgment_target': 'EAV Q1 − EAV Q0',
    'jev_v2/comparative_decision_protocol': 'EAV Q2 − EAV Q1',
    'jev_v2/S_EAV_JEV_minus_S_EAV_GLOBAL_MEAN': 'EAV Q0 동적 − train 전체 평균',
    'jev_v2/S_EAV_JEV_minus_S_EAV_SLOT_MEAN': 'EAV Q0 동적 − train 질문별 평균',
    'jev_v2/J_EAV_Q2_minus_J_EAV_Q2_GLOBAL_MEAN': 'EAV Q2 동적 − train 전체 평균',
    'jev_v2/J_EAV_Q2_minus_J_EAV_Q2_SLOT_MEAN': 'EAV Q2 동적 − train 질문별 평균',
}
CONTRAST_TERMS = {
    'jev_v1/RJ_DESC_minus_R0': {'jev_v1/RJ_DESC': 1, 'jev_v1/R0': -1},
    'jev_v1/RJ_DESC_minus_RJ_NUM': {'jev_v1/RJ_DESC': 1, 'jev_v1/RJ_NUM': -1},
    'jev_v1/RJ_DESC_minus_RL_DESC': {'jev_v1/RJ_DESC': 1, 'jev_v1/RL_DESC': -1},
    'jev_v2/placement_effect_on_jev_advantage': {'jev_v2/P_FINAL_JEV': 1, 'jev_v2/P_FINAL_LEARNED': -1,
                                               'jev_v2/P_QUERY_JEV': -1, 'jev_v2/P_QUERY_LEARNED': 1},
    'jev_v2/audio_evidence': {'jev_v2/S_EA_JEV': 1, 'jev_v2/P_FINAL_JEV': -1},
    'jev_v2/visual_evidence': {'jev_v2/S_EV_JEV': 1, 'jev_v2/P_FINAL_JEV': -1},
    'jev_v2/joint_evidence': {'jev_v2/S_EAV_JEV': 1, 'jev_v2/P_FINAL_JEV': -1},
    'jev_v2/rich_evidence_jev_vs_learning': {'jev_v2/S_EAV_JEV': 1, 'jev_v2/S_EAV_LEARNED': -1},
    'jev_v2/judgment_target': {'jev_v2/J_EAV_Q1': 1, 'jev_v2/S_EAV_JEV': -1},
    'jev_v2/comparative_decision_protocol': {'jev_v2/J_EAV_Q2': 1, 'jev_v2/J_EAV_Q1': -1},
    'jev_v2/S_EAV_JEV_minus_S_EAV_GLOBAL_MEAN': {'jev_v2/S_EAV_JEV': 1, 'jev_v2/S_EAV_GLOBAL_MEAN': -1},
    'jev_v2/S_EAV_JEV_minus_S_EAV_SLOT_MEAN': {'jev_v2/S_EAV_JEV': 1, 'jev_v2/S_EAV_SLOT_MEAN': -1},
    'jev_v2/J_EAV_Q2_minus_J_EAV_Q2_GLOBAL_MEAN': {'jev_v2/J_EAV_Q2': 1, 'jev_v2/J_EAV_Q2_GLOBAL_MEAN': -1},
    'jev_v2/J_EAV_Q2_minus_J_EAV_Q2_SLOT_MEAN': {'jev_v2/J_EAV_Q2': 1, 'jev_v2/J_EAV_Q2_SLOT_MEAN': -1},
}
LIMITATIONS = (
    '공식 test는 과거 HiQuE 평가와 전사 매핑 검토에서 이미 노출되었다. 새 미노출 독립 holdout이 아니다.',
    '기존 dev 최소 CE checkpoint를 그대로 평가했다. 재학습·미세조정·test threshold 탐색·test 기반 조건 재선택은 하지 않았다.',
    'Dev와 test의 차이는 서로 다른 참가자 집단의 기술적 비교이며, 개선 효과나 짝지은 추정량이 아니다.',
    'Baseline, V1, V2 사이에는 과거 실행 조건의 차이가 있다. 각 실험군 내부의 지정된 대조를 중심으로 해석한다.',
    '±는 5개 seed 지표의 표본 SD(ddof=1)이며 신뢰구간이 아니다. 확률 앙상블도 아니다.',
    '95% CI는 같은 참가자 추출을 조건·seed 간 공유하는 클래스별 층화 paired participant bootstrap 10,000회이며 고정 모델에 조건부이다.',
    '14개 대비는 모두 탐색적 비교이며 다중비교 보정을 하지 않았다. CI가 0을 포함하지 않아도 확정적 우월성으로 확대하지 않는다.',
    'Caption EAVC 4개 조건과 원래 주 비교 C_JEV_Q2 − C_LEARNED는 여전히 미평가이다. 다른 대비로 주 비교를 대체하지 않는다.',
    '가중치 교란의 23,000회는 46명 × 5개 seed × 100회 반복 예측이다. 23,000명의 독립 참가자가 아니다.',
    'TOPIC 교란은 같은 질문 슬롯에서 참가자 간 gain을 교환하고, QA 교란은 참가자 안에서 QA 간 gain을 교환한다.',
    'V1 교란은 API-active QA만, V2 교란은 중립 fallback을 포함한 공통 eligible QA를 대상으로 한다.',
    '이 결과로 SOTA, 임상적 신뢰도, 확률 보정의 유효성을 주장하지 않는다.',
)


def finite(value, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('Expected a finite numeric aggregate')
    result = float(value)
    if (minimum is not None and result < minimum) or (maximum is not None and result > maximum):
        raise ValueError('Aggregate outside its allowed range')
    return result


def interval(values, bounded=False):
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError('Expected a two-sided confidence interval')
    result = [finite(value, 0. if bounded else None, 1. if bounded else None) for value in values]
    if result[0] > result[1]:
        raise ValueError('Reversed confidence interval')
    return result


def metric(record, bounded=True):
    values = [finite(value, 0., 1. if bounded else None) for value in record['values']]
    if len(values) != len(SEEDS):
        raise ValueError('Metric requires all five frozen seeds')
    mean, sd = statistics.mean(values), statistics.stdev(values)
    saved_sd = record.get('sample_sd', record.get('std'))
    if abs(finite(record['mean']) - mean) > 1e-10 or abs(finite(saved_sd) - sd) > 1e-10:
        raise ValueError('Aggregate disagrees with saved five-seed values')
    return {'mean': mean, 'sample_sd': sd}


def dev_index(dev_summaries):
    result = {}
    for family, summary in dev_summaries.items():
        for row in summary['conditions']:
            condition = row['policy'] if family == 'hique_v10' else row['condition']
            name = family + '/' + condition
            if name not in LABELS:
                if family == 'hique_v10' and condition in ('FIRST', 'SAME_ROOT_CONCAT', 'SAME_ROOT_MEAN'):
                    continue
                raise ValueError('Unexpected dev condition')
            if name in result or row.get('seeds') != list(SEEDS):
                raise ValueError('Duplicate dev condition or differing seeds')
            result[name] = metric(row['dev']['macro_f1'])
    if set(result) != set(LABELS):
        raise ValueError('Dev summaries do not cover every test condition')
    return result


def pool_diagnostics(records):
    grouped = {}
    for row in records:
        name = row['family'] + '/' + row['condition']
        if name not in DIAGNOSTIC_IDS or row['seed'] not in SEEDS:
            raise ValueError('Unregistered routing diagnostic')
        by_seed = grouped.setdefault(name, {})
        if row['seed'] in by_seed:
            raise ValueError('Duplicate diagnostic seed')
        by_seed[row['seed']] = row
    if set(grouped) != set(DIAGNOSTIC_IDS) or any(set(rows) != set(SEEDS) for rows in grouped.values()):
        raise ValueError('All 40 registered diagnostic runs are required')
    result = []
    for name in DIAGNOSTIC_IDS:
        for mode in ('QA', 'TOPIC'):
            rows = [grouped[name][seed]['permutation_summary'][mode] for seed in SEEDS]
            flips = 0
            for row in rows:
                count = finite(row['label_flip_fraction']['mean'], 0., 1.) * 46 * 100
                if abs(count - round(count)) > 1e-7:
                    raise ValueError('Diagnostic flip fraction cannot represent the fixed prediction count')
                flips += round(count)
            result.append({
                'condition_id': name, 'display_name': LABELS[name], 'mode': mode,
                'completed_seeds': 5, 'participants': 46, 'replicates_per_seed': 100,
                'label_flips': flips, 'repeated_predictions': 23000,
                'label_flip_fraction': flips / 23000.,
                'mean_absolute_probability_change': statistics.mean(
                    finite(row['mean_absolute_probability_change']['mean'], 0., 1.) for row in rows),
                'mean_macro_f1_delta_from_clean': statistics.mean(
                    finite(row['macro_f1_delta_from_clean']['mean'], -1., 1.) for row in rows),
                'mean_source_moved_fraction': statistics.mean(
                    finite(row['source_moved_fraction']['mean'], 0., 1.) for row in rows),
                'mean_numerically_changed_fraction': statistics.mean(
                    finite(row['numerically_changed_fraction']['mean'], 0., 1.) for row in rows),
                'shuffle_population': 'API-active QA' if name.startswith('jev_v1/') else 'Common eligible QA including neutral fallback',
            })
    return result


def public_summary(summary, dev_summaries, source_hashes):
    if (summary.get('status') != 'complete' or summary.get('completed_fits_evaluated') != 130
            or summary.get('participants') != 46 or summary.get('positive_participants') != 14
            or summary.get('seeds') != list(SEEDS) or summary.get('missing_diagnostics') != []
            or summary.get('test_used') is not True or summary.get('retrained') is not False
            or summary.get('prior_test_exposure') is not True or summary.get('test_informs_model_choice') is not False
            or summary.get('ensemble') is not False or summary.get('std_ddof') != 1):
        raise ValueError('Report requires the complete frozen 26-condition test evaluation')
    if (set(summary['unavailable_conditions']) != set(UNAVAILABLE)
            or summary['unavailable_original_primary'] != 'C_JEV_Q2 minus C_LEARNED'):
        raise ValueError('Original unavailable caption stage or primary contrast changed')
    bootstrap = summary['bootstrap']
    if (bootstrap['replicates'] != 10000 or bootstrap['unit'] != 'participant'
            or bootstrap['stratified'] is not True or bootstrap['shared_across_conditions_and_seeds'] is not True):
        raise ValueError('Bootstrap protocol differs')
    if set(source_hashes) != {'test_results', 'dev_hique_v10', 'dev_jev_v1', 'dev_jev_v2', 'report_source'}:
        raise ValueError('Unexpected or missing public provenance label')
    for value in source_hashes.values():
        if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError('Invalid provenance SHA-256')
    dev = dev_index(dev_summaries)
    by_id, conditions = {}, []
    for row in summary['conditions']:
        name = row['family'] + '/' + row['condition']
        if name not in LABELS or name in by_id or row['seeds'] != list(SEEDS):
            raise ValueError('Unexpected condition, duplicate, or differing test seeds')
        by_id[name] = row
    if set(by_id) != set(LABELS):
        raise ValueError('Missing registered test condition')
    for name in LABELS:
        row = by_id[name]
        aggregate = {key: metric(row['test'][key], bounded=key != 'categorical_cross_entropy') for key in METRICS}
        conditions.append({
            'condition_id': name, 'display_name': LABELS[name], 'seeds': list(SEEDS),
            'test': aggregate, 'dev_macro_f1': dev[name],
            'test_minus_dev_macro_f1': aggregate['macro_f1']['mean'] - dev[name]['mean'],
            'test_macro_f1_participant_bootstrap_95ci': interval(row['macro_f1_participant_bootstrap_95ci'], True),
        })
    if set(summary['contrasts']) != set(CONTRAST_LABELS):
        raise ValueError('Expected all 14 predeclared exploratory contrasts')
    contrasts = []
    for name, label in CONTRAST_LABELS.items():
        row = summary['contrasts'][name]
        terms = row['terms']
        if (terms != CONTRAST_TERMS[name]
                or row.get('primary') is not False or row.get('multiplicity_adjusted') is not False):
            raise ValueError('Invalid exploratory contrast terms or primary promotion')
        differences = [sum(coefficient * by_id[condition]['test']['macro_f1']['values'][index]
                           for condition, coefficient in terms.items()) for index in range(5)]
        recorded = row['paired_seed_differences']
        if (len(recorded) != 5 or any(abs(finite(value) - expected) > 1e-10 for value, expected in zip(recorded, differences))
                or abs(finite(row['mean_difference']) - statistics.mean(differences)) > 1e-10
                or abs(finite(row['sample_sd']) - statistics.stdev(differences)) > 1e-10):
            raise ValueError('Contrast disagrees with saved paired seed metrics')
        contrasts.append({'contrast_id': name, 'display_name': label, 'terms': dict(terms),
                          'mean_difference': statistics.mean(differences),
                          'sample_sd': statistics.stdev(differences),
                          'positive_seed_count': sum(value > 0 for value in differences),
                          'participant_bootstrap_95ci': interval(row['participant_bootstrap_95ci']),
                          'primary': False, 'multiplicity_adjusted': False})
    return {
        'schema_version': 1, 'status': 'complete', 'publication_scope': 'aggregate_fields_only',
        'source_sha256': dict(source_hashes), 'condition_count': 26, 'evaluated_checkpoints': 130,
        'test_participants': 46, 'positive_participants': 14, 'negative_participants': 32,
        'seeds': list(SEEDS), 'std_ddof': 1, 'ensemble': False, 'retrained': False,
        'test_informs_model_choice': False, 'prior_test_exposure': True,
        'bootstrap': {'replicates': 10000, 'unit': 'participant', 'stratified': True,
                      'shared_across_conditions_and_seeds': True},
        'conditions': conditions, 'contrasts': contrasts, 'diagnostics': pool_diagnostics(summary['diagnostics']),
        'unavailable_conditions': list(UNAVAILABLE),
        'unavailable_original_primary': 'C_JEV_Q2 minus C_LEARNED',
        'limitations_ko': list(LIMITATIONS),
    }


def pm(record):
    return f"{record['mean']:.4f} ± {record['sample_sd']:.4f}"


def korean_notes(summary):
    lines = ['HiQuE Baseline → Jev V1 → Jev V2: 고정 모델의 test 결과', '',
             '26개 조건 × 5개 seed = 기존 checkpoint 130개 평가 완료.',
             'Test 46명: 우울 14명, 비우울 32명. 모든 조건에서 동일한 참가자를 평가.',
             '각 지표는 0–1 척도. 표의 Δ는 test Macro-F1 − dev Macro-F1.',
             'E0=기존 설명, EA=음성 시간 정보 추가, EV=시각 시간 정보 추가, EAV=둘 다 추가.',
             'Q0=기존 해석가능성 중심 Score, Q1=과제 관련성 중심 Score, Q2=양방향 쌍별 Choice.',
             '전체·질문별 평균 gain은 원래 train 자료에서 고정한 값이며 test에서 다시 계산하지 않음.',
             '등록된 실험 순서대로 제시하며 test 순위로 조건을 고르지 않음.', '']
    indexed = {row['condition_id']: row for row in summary['conditions']}
    for title, names in GROUPS:
        lines += [title, '조건 | dev Macro-F1 | test Macro-F1 ± SD | Δ(test-dev) | 우울 recall ± SD | 특이도 ± SD | AP ± SD']
        for name in names:
            row = indexed[name]
            test = row['test']
            lines.append(f"{name} ({row['display_name']}) | {row['dev_macro_f1']['mean']:.4f} | "
                         f"{pm(test['macro_f1'])} | {row['test_minus_dev_macro_f1']:+.4f} | "
                         f"{pm(test['sensitivity'])} | {pm(test['specificity'])} | {pm(test['average_precision'])}")
        lines.append('')
    lines += ['지정한 14개 짝지은 대비: test Macro-F1 차이',
              '대비 | 평균 차이 | participant bootstrap 95% CI | 양수인 seed 수']
    for row in summary['contrasts']:
        low, high = row['participant_bootstrap_95ci']
        lines.append(f"{row['display_name']} | {row['mean_difference']:+.4f} | [{low:+.4f}, {high:+.4f}] | {row['positive_seed_count']}/5")
    lines += ['', 'QA별 gain에 대한 예측 의존성',
              '조건 | 교란 | 판정 변경 / 반복 예측 | 변경률 | 평균 |Δp(우울)| | 평균 ΔMacro-F1',
              '각 행 분모 23,000 = test 46명 × 5개 seed × 100회. 독립 참가자 수는 46명.']
    for row in summary['diagnostics']:
        lines.append(f"{row['condition_id']} | {row['mode']} | {row['label_flips']}/{row['repeated_predictions']} | "
                     f"{row['label_flip_fraction']:.4%} | {row['mean_absolute_probability_change']:.8f} | "
                     f"{row['mean_macro_f1_delta_from_clean']:+.6f}")
    lines += ['', '해석 범위와 미완료 조건', *['- ' + item for item in LIMITATIONS], '',
              '집계 근거 SHA-256: ' + summary['source_sha256']['test_results'], '']
    return '\n'.join(lines)


def csv_table(summary):
    stream = io.StringIO(newline='')
    writer = csv.writer(stream)
    writer.writerow(['condition_id', 'description_ko', 'dev_macro_f1_mean', 'dev_macro_f1_sample_sd',
                     'test_macro_f1_mean', 'test_macro_f1_sample_sd', 'test_minus_dev_macro_f1',
                     'test_macro_f1_ci_low', 'test_macro_f1_ci_high',
                     'positive_recall_mean', 'positive_recall_sample_sd', 'specificity_mean',
                     'specificity_sample_sd', 'average_precision_mean', 'average_precision_sample_sd'])
    for row in summary['conditions']:
        test = row['test']
        writer.writerow([row['condition_id'], row['display_name'], row['dev_macro_f1']['mean'], row['dev_macro_f1']['sample_sd'],
                         test['macro_f1']['mean'], test['macro_f1']['sample_sd'], row['test_minus_dev_macro_f1'],
                         *row['test_macro_f1_participant_bootstrap_95ci'],
                         *[test[name][field] for name in ('sensitivity', 'specificity', 'average_precision')
                           for field in ('mean', 'sample_sd')]])
    return stream.getvalue()


def text_once(path, text):
    payload = text.encode('utf-8')
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError('Refusing to replace a report bound to different results')
    else:
        with path.open('xb') as stream:
            os.chmod(path, 0o600)
            stream.write(payload)


def report(output=OUTPUT, dev_root=DEV_ROOT):
    output = private_output(output)
    destination = output / 'evaluation'
    source = destination / 'results.json'
    dev_paths = {family: Path(dev_root) / relative for family, relative in DEV_FILES.items()}
    sources = {'test_results': digest(source), 'report_source': digest(__file__),
               **{'dev_' + family: digest(path) for family, path in dev_paths.items()}}
    result = public_summary(read_json(source), {family: read_json(path) for family, path in dev_paths.items()}, sources)
    write_once(destination / 'test_summary.json', result)
    text_once(destination / 'test_results_notes_ko.txt', korean_notes(result))
    text_once(destination / 'test_results_by_condition.csv', csv_table(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--dev-root', type=Path, default=DEV_ROOT)
    args = parser.parse_args()
    result = report(args.output, args.dev_root)
    print(canonical({'status': result['status'], 'conditions': result['condition_count'],
                     'contrasts': len(result['contrasts']), 'pooled_diagnostics': len(result['diagnostics'])}))


if __name__ == '__main__':
    main()
