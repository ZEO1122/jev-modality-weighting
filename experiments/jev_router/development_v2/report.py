"""Offline Korean notes and seed-point figure from saved V2 results only.

No training modules, model runtimes, provider clients or patient transcripts are
imported. Diagnostic probabilities are read from completed saved NPZ artifacts.
The report never promotes a secondary contrast when the primary is unavailable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

SEEDS = (101, 211, 307, 401, 503)
PRIMARY_ID = 'full_pipeline_jev_vs_same_information_learning'
PRIMARY_TERMS = {'C_JEV_Q2': 1, 'C_LEARNED': -1}
MODES = ('QA', 'TOPIC')
STAGE_NAMES = {1: 'Placement', 2: 'Audio / visual evidence', 3: 'Judgment protocol', 4: 'Audio caption'}
STAGE_COLORS = {1: '#2563eb', 2: '#0f766e', 3: '#7c3aed', 4: '#b45309'}


def read_json(path):
    with Path(path).open(encoding='utf8') as stream:
        return json.load(stream)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def validate_summary(summary, unavailable):
    rows = summary.get('conditions')
    if not isinstance(rows, list) or len(rows) not in (20, 24):
        raise ValueError('Report requires twenty completed conditions or the full twenty-four-condition matrix')
    if (summary.get('completed_fits') != len(rows) * len(SEEDS)
            or summary.get('registered_fits') != 120 or summary.get('test_used') is not False
            or summary.get('ensemble') is not False or summary.get('std_ddof') != 1):
        raise ValueError('Saved summary disagrees with the registered evaluation scope')
    by_id = {}
    for row in rows:
        name = row.get('condition')
        if (not isinstance(name, str) or re.fullmatch(r'[A-Z][A-Z0-9_]{1,63}', name) is None
                or name in by_id or row.get('seeds') != list(SEEDS)):
            raise ValueError('Condition identity or five-seed coverage is invalid')
        if row['definition'].get('stage') not in STAGE_NAMES:
            raise ValueError('Condition stage is not registered')
        by_id[name] = row
        for metric in ('macro_f1', 'sensitivity', 'average_precision'):
            if metric not in row['dev']:
                if metric == 'macro_f1':
                    raise ValueError('Macro-F1 is required')
                continue
            record = row['dev'][metric]
            values = np.asarray(record.get('values'), dtype=float)
            if (values.shape != (5,) or not np.isfinite(values).all()
                    or np.any((values < 0) | (values > 1))
                    or not np.isclose(record['mean'], values.mean(), rtol=0, atol=1e-10)
                    or not np.isclose(record['sample_sd'], values.std(ddof=1), rtol=0, atol=1e-10)):
                raise ValueError('Saved metric mean/sample-SD disagrees with all five seeds')
    missing = set(summary.get('missing_conditions', []))
    blocked = set(unavailable.get('conditions', [])) if unavailable else set()
    if missing & set(by_id) or blocked & set(by_id):
        raise ValueError('Availability records conflict with completed conditions')
    if len(rows) == 20 and (len(missing) != 4 or missing != blocked):
        raise ValueError('Twenty-condition report requires explicit disposition of the four unavailable arms')
    if len(rows) == 24 and (missing or blocked or summary.get('status') != 'complete'):
        raise ValueError('Full-matrix summary has stale or conflicting availability metadata')
    primary_available = PRIMARY_ID in summary.get('contrasts', {})
    for name, contrast in summary.get('contrasts', {}).items():
        terms = contrast.get('terms', {})
        if not terms or not set(terms).issubset(by_id) or sum(terms.values()) != 0:
            raise ValueError('Contrast refers to unavailable or invalid terms')
        seed_delta = sum(coefficient * np.asarray(by_id[condition]['dev']['macro_f1']['values'], float)
                         for condition, coefficient in terms.items())
        if (not np.allclose(contrast['paired_seed_differences'], seed_delta, rtol=0, atol=1e-10)
                or not np.isclose(contrast['mean_difference'], seed_delta.mean(), rtol=0, atol=1e-10)):
            raise ValueError('Saved contrast disagrees with paired seed results')
        interval = np.asarray(contrast.get('participant_bootstrap_95ci'), float)
        if interval.shape != (2,) or not np.isfinite(interval).all() or interval[0] > interval[1]:
            raise ValueError('Invalid saved participant-bootstrap interval')
        if contrast.get('primary') is True and (name != PRIMARY_ID or terms != PRIMARY_TERMS):
            raise ValueError('A secondary contrast cannot replace the registered primary')
    if primary_available:
        if summary['contrasts'][PRIMARY_ID].get('primary') is not True:
            raise ValueError('Primary contrast was mislabeled')
    elif PRIMARY_ID not in summary.get('unavailable_contrasts', []):
        raise ValueError('Missing primary contrast must be explicitly recorded as unavailable')
    if unavailable and unavailable.get('primary_contrast_available') is False and primary_available:
        raise ValueError('Primary availability metadata conflicts')
    return primary_available


def validate_probabilities(value, expected_shape):
    value = np.asarray(value, dtype=np.float64)
    if (value.shape != expected_shape or not np.isfinite(value).all()
            or np.any((value < 0) | (value > 1))
            or not np.allclose(value.sum(axis=-1), 1, rtol=0, atol=1e-6)):
        raise ValueError('Saved diagnostic probabilities have invalid shape or values')
    return value


def collect_diagnostics(output, rows):
    """Aggregate existing completed diagnostics, without predicting anything."""
    pooled = []
    for row in rows:
        condition = row['condition']
        totals = {mode: {'flips': 0, 'repeated_predictions': 0, 'absolute_change_sum': 0.,
                         'maximum_absolute_probability_change': 0.} for mode in MODES}
        completed_seeds = []
        for seed in SEEDS:
            directory = Path(output) / 'runs' / (condition + '_seed' + str(seed)) / 'routing_diagnostics_with_layers'
            completion = directory / 'complete.json'
            if not completion.exists():
                continue
            record = read_json(completion)
            if (record.get('status') != 'complete' or record.get('condition') != condition
                    or record.get('seed') != seed or record.get('retrained') is not False
                    or record.get('replicates_per_mode') != 100):
                raise ValueError('Diagnostic completion metadata differs from the registered fixed-checkpoint check')
            hashes = record.get('artifact_hashes', {})
            if 'predictions.npz' not in hashes:
                raise ValueError('Diagnostic probabilities lack a hash binding')
            for name, expected in hashes.items():
                if Path(name).name != name or digest(directory / name) != expected:
                    raise ValueError('Completed diagnostic artifact changed')
            with np.load(directory / 'predictions.npz', allow_pickle=False) as saved:
                clean = validate_probabilities(saved['clean'], (32, 2))[:, 1]
                for mode in MODES:
                    altered = validate_probabilities(saved[mode], (100, 32, 2))[..., 1]
                    change = np.abs(altered - clean)
                    values = totals[mode]
                    values['flips'] += int(np.count_nonzero((altered > .5) != (clean > .5)))
                    values['repeated_predictions'] += int(change.size)
                    values['absolute_change_sum'] += float(change.sum())
                    values['maximum_absolute_probability_change'] = max(
                        values['maximum_absolute_probability_change'], float(change.max()))
            completed_seeds.append(seed)
        if completed_seeds:
            for mode in MODES:
                values = totals[mode]
                pooled.append({'condition': condition, 'mode': mode, 'completed_seeds': completed_seeds,
                    'flips': values['flips'], 'repeated_predictions': values['repeated_predictions'],
                    'mean_absolute_probability_change': values['absolute_change_sum'] / values['repeated_predictions'],
                    'maximum_absolute_probability_change': values['maximum_absolute_probability_change']})
    return pooled


def korean_notes(summary, unavailable, diagnostics, source_name, source_sha256, primary_available):
    count = len(summary['conditions'])
    lines = [
        'HiQuE / Jev V2 — 저장 결과 정리', '',
        f'완료: {count}조건 × 5개 seed = {count * 5}회 학습 / 등록된 전체 120회.',
        '평가: dev 32명. 반복 dev 선택과 과거 test·전사 노출 이후의 탐색적 비교.',
        '수치는 5개 seed의 평균 ± 표본 표준편차(ddof=1). ensemble 성능이 아님.',
    ]
    if primary_available:
        lines += ['주 대비: C_JEV_Q2 − C_LEARNED. 아래의 주 대비 결과를 사용.',
                  '평균값 또는 단일 seed만으로 성능 우월성이나 임상 타당성을 확정하지 않음.']
    else:
        lines += ['주 대비 C_JEV_Q2 − C_LEARNED: 계산 불가.',
                  '오디오-caption 단계의 4조건·20회 학습이 미실행이므로 원래 주 가설은 평가되지 않음.',
                  '완료된 다른 대비를 주 결과로 승격하지 않음.']
        if unavailable.get('schema_passed') is False:
            valid = unavailable.get('valid_synthetic_captions')
            total = unavailable.get('synthetic_caption_count')
            if type(valid) is int and type(total) is int:
                lines.append(f'Caption 사전 합성 검사: 고정 schema 통과 {valid}/{total}; 실제 임상 오디오 caption 결과로 대체하지 않음.')
        if unavailable.get('planned_requests_not_issued') is not None:
            lines.append(f"해당 단계에서 발행하지 않은 계획 요청: {int(unavailable['planned_requests_not_issued']):,}회.")
    lines += ['', '조건별 성능',
              '조건 | Macro-F1 평균 ± 표본SD | 우울군 recall | AUPRC(AP)',
              'AUPRC 열은 저장된 average_precision을 뜻하며 PR 곡선의 사다리꼴 면적과 구분함.']
    for row in summary['conditions']:
        metric = row['dev']['macro_f1']
        recall = row['dev'].get('sensitivity')
        ap = row['dev'].get('average_precision')
        recall_text = f"{recall['mean']:.4f}" if recall is not None else '미기록'
        ap_text = f"{ap['mean']:.4f}" if ap is not None else '미기록'
        lines.append(f"{row['condition']} | {metric['mean']:.4f} ± {metric['sample_sd']:.4f} | {recall_text} | {ap_text}")
    lines += ['', '조건 읽는 법',
        'P_QUERY/P_FINAL: attention query-row / 최종 unimodal 표현에 gain 적용.',
        'E0: 기존 설명, EA: 음성 시간 구간 관측, EV: 얼굴 AU·pose 관측, EAV: 두 관측 결합.',
        'UNIFORM/GLOBAL_MEAN/SLOT_MEAN/LEARNED/JEV: 중립 / train 전체 평균 / train 슬롯 평균 / 학습형 / Jev gain.',
        'Q0/Q1/Q2: 기존 해석가능성 / 과제 관련성 / 양방향 쌍별 비교. Q2는 질문 형식·집계·gain 범위도 함께 바뀜.',
        '', '사전 지정 대비 — Macro-F1 차이 및 참가자 paired bootstrap 95% 구간']
    for name, contrast in summary.get('contrasts', {}).items():
        lower, upper = contrast['participant_bootstrap_95ci']
        label = '주 대비' if contrast['primary'] else '보조·탐색적 대비'
        lines.append(f"{name} ({label}): {contrast['mean_difference']:+.6f} [{lower:+.6f}, {upper:+.6f}]")
    lines += ['구간은 같은 참가자를 모든 조건·5개 seed에 함께 재표집한 10,000회 결과.',
              '고정 학습 모델에 조건부이며 checkpoint 선택·반복 dev 활용·학습 불확실성을 제거하지 못함.']
    missing_contrasts = summary.get('unavailable_contrasts', [])
    if missing_contrasts:
        lines.append('계산 불가 대비: ' + ', '.join(missing_contrasts))
    lines += ['', '저장된 fixed-checkpoint shuffle 진단',
        '조건 | 조작 | 진단 완료 seed | 클래스 변화/반복 예측 | 평균 |Δp| | 최대 |Δp|',
        'QA는 같은 참가자 내, TOPIC은 같은 슬롯의 참가자 간 AVT gain 교환. 공통 적격 QA와 neutral fallback을 포함함.']
    if not diagnostics:
        lines.append('완료된 routing_diagnostics_with_layers 기록 없음. 진단 수치를 생성하거나 추론하지 않음.')
    for row in diagnostics:
        lines.append(f"{row['condition']} | {row['mode']} | {len(row['completed_seeds'])}/5 | "
            f"{row['flips']}/{row['repeated_predictions']} | {row['mean_absolute_probability_change']:.8f} | "
            f"{row['maximum_absolute_probability_change']:.8f}")
    lines += ['분모는 32명의 dev 참가자를 seed와 shuffle마다 반복 평가한 횟수이며 독립 참가자 수가 아님.',
        '클래스가 그대로여도 확률·내부 표현은 달라질 수 있음. 변화가 크다는 것만으로 올바른 QA 가중치의 유용성이 입증되지는 않음.',
        '이 표는 저장된 확률 배열의 재집계이며 재학습한 global/slot 대조군의 성능 비교와 구분함.',
        '', '자료와 범위', f'성능 원본: {source_name}', f'원본 SHA-256: {source_sha256}',
        '진단 원본: runs/<조건>_seed<seed>/routing_diagnostics_with_layers/{complete.json,predictions.npz}.',
        '진단 완료 기록의 artifact_hashes를 확인한 뒤 확률 변화·클래스 변화를 계산함.',
        '이 보고 단계에서는 모델 추론·특징 추출·API 호출·학습을 수행하지 않음. 참가자 ID는 출력하지 않음.']
    return '\n'.join(lines) + '\n'


def plot_conditions(rows, destination, primary_available):
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    count = len(rows)
    figure, axis = plt.subplots(figsize=(12.4, max(9.4, .40 * count + 2.4)))
    figure.subplots_adjust(left=.31, right=.95, top=.84, bottom=.12)
    means = np.asarray([row['dev']['macro_f1']['mean'] for row in rows], float)
    deviations = np.asarray([row['dev']['macro_f1']['sample_sd'] for row in rows], float)
    jitter = np.linspace(-.14, .14, 5)
    stages = [row['definition']['stage'] for row in rows]
    for index, row in enumerate(rows):
        color = STAGE_COLORS[stages[index]]
        axis.axhspan(index - .47, index + .47, color=color, alpha=.045, zorder=0)
        points = np.asarray(row['dev']['macro_f1']['values'], float)
        axis.scatter(points, index + jitter, s=24, color=color, alpha=.70, edgecolors='white',
                     linewidths=.35, zorder=3)
        axis.errorbar(means[index], index, xerr=deviations[index], fmt='D', markersize=4.4,
                      color='#111827', capsize=3.2, elinewidth=1.2, zorder=4)
        if index and stages[index] != stages[index - 1]:
            axis.axhline(index - .5, color='#cbd5e1', linewidth=1)
    axis.set_yticks(np.arange(count))
    axis.set_yticklabels([row['condition'] for row in rows], fontsize=9.5)
    axis.set_ylim(count - .4, -.6)
    axis.set_xlim(min(0., float((means - deviations).min()) - .025),
                  max(1., float((means + deviations).max()) + .025))
    axis.set_xticks(np.linspace(0, 1, 11))
    axis.set_xlabel('Dev Macro-F1 — points: 5 seeds; diamond/error bar: mean ± sample SD (ddof=1)', fontsize=10)
    axis.grid(axis='x', color='#e2e8f0', linewidth=.8)
    axis.tick_params(axis='y', length=0, pad=8)
    for name in ('top', 'right', 'left'):
        axis.spines[name].set_visible(False)
    figure.suptitle(f'HiQuE / Jev V2: {count} completed conditions', x=.04, y=.975,
                    ha='left', fontsize=17, fontweight='bold', color='#0f172a')
    figure.text(.04, .932, 'Development split: 32 participants | Exploratory after repeated dev selection',
                ha='left', fontsize=11, color='#334155')
    primary_text = ('Primary contrast available; assess its paired interval in the accompanying notes.' if primary_available
                    else 'Primary contrast unavailable: the audio-caption stage was not executed.')
    figure.text(.04, .898, primary_text, ha='left', fontsize=11, color='#9a3412', fontweight='bold')
    handles = [Line2D([0], [0], marker='o', linestyle='none', color=STAGE_COLORS[stage],
                      markersize=6, label=f'{stage}. {STAGE_NAMES[stage]}') for stage in dict.fromkeys(stages)]
    figure.legend(handles=handles, loc='lower left', bbox_to_anchor=(.035, .035),
                  ncol=min(4, len(handles)), frameon=False, fontsize=9)
    figure.text(.04, .012, 'Five seeds are model runs, not additional participants. Error bars show SD, not a confidence interval.',
                fontsize=9, color='#475569')
    destination = Path(destination)
    temporary = destination.with_name(destination.stem + '.writing.png')
    figure.savefig(temporary, dpi=180, facecolor='white',
                   metadata={'Software': 'HiQuE V2 offline report'})
    plt.close(figure)
    temporary.replace(destination)


def generate_report(output):
    output = Path(output).resolve()
    evaluation = output / 'evaluation'
    full, partial = evaluation / 'results.json', evaluation / 'results_20_conditions.json'
    source = full if full.exists() else partial
    if not source.is_file():
        raise FileNotFoundError('The completed twenty-condition or full-matrix summary is not available')
    summary = read_json(source)
    unavailable_path = output / 'unavailable_conditions.json'
    unavailable = read_json(unavailable_path) if unavailable_path.exists() else {}
    primary_available = validate_summary(summary, unavailable)
    diagnostics = collect_diagnostics(output, summary['conditions'])
    notes = korean_notes(summary, unavailable, diagnostics, source.name, digest(source), primary_available)
    figure_path = evaluation / 'conditions_dev_macro_f1.png'
    notes_path = evaluation / 'results_notes_ko.txt'
    plot_conditions(summary['conditions'], figure_path, primary_available)
    temporary = notes_path.with_name(notes_path.name + '.writing')
    temporary.write_text(notes, encoding='utf8')
    temporary.replace(notes_path)
    return {'status': 'saved_results_reported', 'conditions': len(summary['conditions']),
        'completed_fits': summary['completed_fits'], 'primary_contrast_available': primary_available,
        'reported_diagnostic_rows': len(diagnostics),
        'files': [notes_path.name, figure_path.name], 'source_sha256': digest(source),
        'model_inference_performed': False, 'api_calls': 0, 'participant_ids_exported': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(generate_report(args.output), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
