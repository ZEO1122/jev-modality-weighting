"""Participant-level evaluation and fixed-checkpoint routing diagnostics.

This module never tunes a threshold, chooses a seed, or trains a model. The
bootstrap resamples participants jointly across conditions and all five seeds;
seeds are not treated as additional patients or averaged into an ensemble.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

METRICS = (
    'macro_precision', 'macro_recall', 'macro_f1', 'weighted_precision',
    'weighted_recall', 'weighted_f1', 'gmean', 'sensitivity', 'specificity',
    'positive_f1', 'accuracy', 'average_precision', 'auroc', 'brier_score',
    'categorical_cross_entropy',
)


def metrics(truth, probabilities):
    """Binary argmax metrics, with an exact 0.5 tie assigned to class zero."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    truth = np.asarray(truth)
    probability = np.asarray(probabilities, dtype=np.float64)
    if truth.ndim != 1 or not len(truth) or not np.isin(truth, [0, 1]).all():
        raise ValueError('Nonempty binary participant labels are required')
    if probability.shape != (len(truth), 2) or not np.isfinite(probability).all():
        raise ValueError('Expected finite participant-by-two probabilities')
    if np.any((probability < 0) | (probability > 1)) or not np.allclose(
            probability.sum(axis=1), 1, rtol=0, atol=1e-6):
        raise ValueError('Class probabilities must be normalized')
    truth = truth.astype(np.int64)
    predicted = (probability[:, 1] > 0.5).astype(np.int64)
    confusion = np.bincount(2 * truth + predicted, minlength=4).reshape(2, 2)
    tp = np.diag(confusion).astype(float)
    support = confusion.sum(axis=1)
    selected = confusion.sum(axis=0)
    precision = np.divide(tp, selected, out=np.zeros(2), where=selected != 0)
    recall = np.divide(tp, support, out=np.zeros(2), where=support != 0)
    denominator = support + selected
    f1 = np.divide(2 * tp, denominator, out=np.zeros(2), where=denominator != 0)
    result = {}
    for name, values in [('precision', precision), ('recall', recall), ('f1', f1)]:
        result['macro_' + name] = float(values.mean())
        result['weighted_' + name] = float(np.dot(values, support) / len(truth))
    normalized = probability / probability.sum(axis=1, keepdims=True)
    result.update(
        gmean=float(np.sqrt(recall[0] * recall[1])),
        sensitivity=float(recall[1]), specificity=float(recall[0]),
        positive_f1=float(f1[1]), accuracy=float(tp.sum() / len(truth)),
        average_precision=(float(average_precision_score(truth, probability[:, 1]))
                           if len(np.unique(truth)) == 2 else None),
        auroc=(float(roc_auc_score(truth, probability[:, 1]))
               if len(np.unique(truth)) == 2 else None),
        brier_score=float(np.mean((probability[:, 1] - truth) ** 2)),
        categorical_cross_entropy=float(-np.log(np.clip(
            normalized[np.arange(len(truth)), truth], 1e-7, 1 - 1e-7)).mean()),
        confusion_matrix=confusion.tolist(), participants=len(truth),
        predicted_positive=int(predicted.sum()), threshold=0.5,
        tie_rule='class_zero',
    )
    return result


def bootstrap_indices(truth, replicates=10000, seed=20261010):
    truth = np.asarray(truth)
    if truth.ndim != 1 or not np.isin(truth, [0, 1]).all() or replicates < 1:
        raise ValueError('Invalid labels or bootstrap count')
    groups = [np.flatnonzero(truth == label) for label in (0, 1)]
    if any(len(group) == 0 for group in groups):
        raise ValueError('Stratified bootstrap requires both classes')
    rng = np.random.default_rng(seed)
    return np.concatenate([
        rng.choice(group, (replicates, len(group)), replace=True) for group in groups
    ], axis=1)


def bootstrap_macro_f1(truth, probabilities, indices):
    """Mean per-seed Macro-F1 in each shared participant bootstrap replicate."""
    truth = np.asarray(truth, dtype=bool)[indices][None, :, :]
    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 2:
        raise ValueError('Expected seed-by-participant positive probabilities')
    predicted = (probabilities > 0.5)[:, indices]
    tp = np.sum(predicted & truth, axis=-1)
    tn = np.sum(~predicted & ~truth, axis=-1)
    fp = np.sum(predicted & ~truth, axis=-1)
    fn = np.sum(~predicted & truth, axis=-1)
    pos_den, neg_den = 2 * tp + fp + fn, 2 * tn + fp + fn
    pos = np.divide(2 * tp, pos_den, out=np.zeros(tp.shape, float), where=pos_den != 0)
    neg = np.divide(2 * tn, neg_den, out=np.zeros(tn.shape, float), where=neg_den != 0)
    return ((pos + neg) / 2).mean(axis=0)


def shuffle_gains(gains, active, mode, rng):
    """Move whole AVT vectors only among active slots; fallback never moves.

    Source indices are retained to distinguish a real permutation between equal
    vectors from a numerically changed gain. Topic shuffle is an evaluation-only
    counterfactual; it is not used as cross-participant context in the model.
    """
    gains = np.asarray(gains, dtype=np.float32)
    active = np.asarray(active, dtype=bool)
    if gains.shape != active.shape + (3,) or not np.isfinite(gains).all():
        raise ValueError('Gain and active-mask shapes disagree')
    if mode not in ('QA', 'TOPIC'):
        raise ValueError('Unknown shuffle mode')
    source = np.arange(active.size, dtype=np.int64).reshape(active.shape)
    if mode == 'QA':
        for participant in range(len(active)):
            slots = np.flatnonzero(active[participant])
            source[participant, slots] = source[participant, rng.permutation(slots)]
    else:
        for slot in range(active.shape[1]):
            participants = np.flatnonzero(active[:, slot])
            source[participants, slot] = source[rng.permutation(participants), slot]
    shuffled = gains.reshape(-1, 3)[source]
    original = np.arange(active.size).reshape(active.shape)
    changed = np.max(np.abs(shuffled - gains), axis=-1) > 1e-6
    count = int(active.sum())
    return shuffled, source, {
        'active_slots': count,
        'source_moved_fraction': float(np.sum((source != original) & active) / count) if count else 0.,
        'numerically_changed_fraction': float(np.sum(changed & active) / count) if count else 0.,
    }


def prediction_change(truth, clean, altered):
    clean, altered = np.asarray(clean), np.asarray(altered)
    return {
        'metrics': metrics(truth, altered),
        'macro_f1_delta_from_clean': metrics(truth, altered)['macro_f1'] - metrics(truth, clean)['macro_f1'],
        'mean_absolute_probability_change': float(np.abs(altered[:, 1] - clean[:, 1]).mean()),
        'label_flip_fraction': float(np.mean((altered[:, 1] > .5) != (clean[:, 1] > .5))),
    }


def _runner():
    path = Path(__file__).with_name('experiment.py')
    spec = importlib.util.spec_from_file_location('hique_router_evaluation_runner', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def summarize(output):
    runner = _runner()
    output = Path(output).resolve()
    config = runner.read_json(output / 'frozen_config.json')
    runner.verify_contract(config)
    records = [runner.validate_run(output / 'runs' / (condition + '_seed' + str(seed)), config)
               for condition in config['runtime']['conditions'] for seed in config['runtime']['seeds']]
    indices = bootstrap_indices(config['labels']['dev'], **config['bootstrap'])
    runner.save_array_once(output / 'participant_bootstrap_indices.npy', indices)
    rows, bootstrap = [], {}
    for condition in config['runtime']['conditions']:
        selected = [record for record in records if record['condition'] == condition]
        row = {'condition': condition, 'seeds': config['runtime']['seeds'], 'train': {}, 'dev': {}}
        for split in ('train', 'dev'):
            for name in METRICS:
                values = np.asarray([record[split][name] for record in selected], dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError('Cannot aggregate missing/nonfinite metric: ' + name)
                row[split][name] = {'values': values.tolist(), 'mean': float(values.mean()),
                                    'sample_sd': float(values.std(ddof=1))}
        probabilities = []
        for seed in config['runtime']['seeds']:
            path = output / 'runs' / (condition + '_seed' + str(seed)) / 'dev_predictions.npz'
            with np.load(path, allow_pickle=False) as saved:
                probabilities.append(saved['probability'])
        bootstrap[condition] = bootstrap_macro_f1(config['labels']['dev'], probabilities, indices)
        row['macro_f1_participant_bootstrap_95ci'] = np.percentile(bootstrap[condition], [2.5, 97.5]).tolist()
        rows.append(row)
    lookup = {row['condition']: row for row in rows}
    contrasts = {}
    for left, right in config['runtime']['contrasts']:
        delta = np.asarray(lookup[left]['dev']['macro_f1']['values']) - lookup[right]['dev']['macro_f1']['values']
        contrasts[left + '_minus_' + right] = {
            'mean_difference': float(delta.mean()), 'sample_sd': float(delta.std(ddof=1)),
            'paired_seed_differences': delta.tolist(), 'positive_seed_count': int((delta > 0).sum()),
            'participant_bootstrap_95ci': np.percentile(bootstrap[left] - bootstrap[right], [2.5, 97.5]).tolist(),
        }
    summary = {
        'status': 'complete', 'runs': len(records), 'conditions': rows, 'contrasts': contrasts,
        'provider_metadata': config.get('provider_metadata', {}), 'bootstrap': config['bootstrap'],
        'ensemble': False, 'test_used': False, 'dev_selected_exploratory': True,
        'uncertainty_limitation': 'Participant bootstrap conditions on these fitted models; it does not remove dev checkpoint selection or prior exposure.',
        'config_sha256': runner.digest(output / 'frozen_config.json'),
        'historical_H_FROZEN': runner.read_json(config['baseline_manifest'])['dev_table1'],
        'historical_comparison_note': 'Historical H has a different minibatch schedule; it is descriptive, not the isolated router contrast.',
    }
    runner.write_once(output / 'results.json', summary)
    return summary


def diagnose(output, condition='RJ_DESC', seed=101):
    """Evaluate 100 prespecified QA and topic shuffles, without retraining."""
    runner = _runner()
    output = Path(output).resolve()
    config = runner.read_json(output / 'frozen_config.json')
    runner.verify_contract(config)
    if condition not in ('RJ_DESC', 'HJ_DESC', 'RJ_NUM') or seed not in config['runtime']['seeds']:
        raise ValueError('Fixed-gain trained condition and registered seed required')
    run = output / 'runs' / (condition + '_seed' + str(seed))
    completion = runner.validate_run(run, config)
    destination = run / 'routing_diagnostics'
    if (destination / 'complete.json').exists():
        result = runner.read_json(destination / 'complete.json')
        if result['checkpoint_sha256'] != runner.digest(run / 'best.weights.h5'):
            raise ValueError('Diagnostic checkpoint changed')
        for name, expected in result['artifact_hashes'].items():
            if runner.digest(destination / name) != expected:
                raise ValueError('Diagnostic artifact changed: ' + name)
        return result
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('Archive incomplete diagnostics before retry')
    destination.mkdir(parents=True, exist_ok=True)
    ns, _ = runner.audited_v9(output)
    module = runner.load_module('hique_router_diagnostic_model', runner.HERE / 'model.py')
    model = module.build_model(condition=condition, seed=seed)
    model.load_weights(str(run / 'best.weights.h5'))
    inputs, truth, sidecars = runner.load_split_inputs(config, condition)
    clean = ns['infer_probabilities'](model, inputs['dev'], runner.BATCH_SIZE)
    with np.load(run / 'dev_predictions.npz', allow_pickle=False) as saved:
        np.testing.assert_allclose(clean, saved['probabilities'], rtol=0, atol=1e-7)
    active = sidecars['dev']['active']
    all_predictions, reports, maps = {}, {}, {}
    for mode in ('QA', 'TOPIC'):
        rng = np.random.default_rng(config['diagnostics']['seed'])
        probability_rows, report_rows, source_rows = [], [], []
        for _ in range(config['diagnostics']['replicates']):
            gains, source, movement = shuffle_gains(inputs['dev'][-1], active, mode, rng)
            altered = [*inputs['dev'][:-1], gains]
            prediction = ns['infer_probabilities'](model, altered, runner.BATCH_SIZE)
            report_rows.append({**movement, **prediction_change(truth['dev'], clean, prediction)})
            probability_rows.append(prediction)
            source_rows.append(source)
        all_predictions[mode] = np.asarray(probability_rows)
        maps[mode] = np.asarray(source_rows)
        reports[mode] = report_rows
    uniform = [*inputs['dev'][:-1], np.ones_like(inputs['dev'][-1])]
    uniform_probability = ns['infer_probabilities'](model, uniform, runner.BATCH_SIZE)
    np.savez_compressed(destination / 'predictions.npz', participant_ids=config['participants']['dev'],
        truth=truth['dev'], clean=clean, uniform=uniform_probability, **all_predictions)
    np.savez_compressed(destination / 'shuffle_sources.npz', active=active, **maps)
    runner.write_once(destination / 'permutations.json', reports)
    result = {
        'status': 'complete', 'condition': condition, 'seed': seed, 'retrained': False,
        'checkpoint_sha256': runner.digest(run / 'best.weights.h5'),
        'config_sha256': completion['config_sha256'], 'specification': config['diagnostics'],
        'uniform': prediction_change(truth['dev'], clean, uniform_probability),
        'permutation_summary': {},
    }
    for mode, values in reports.items():
        result['permutation_summary'][mode] = {}
        for name in ('macro_f1_delta_from_clean', 'mean_absolute_probability_change',
                     'label_flip_fraction', 'source_moved_fraction', 'numerically_changed_fraction'):
            measures = np.asarray([row[name] for row in values])
            result['permutation_summary'][mode][name] = {
                'mean': float(measures.mean()), 'permutation_percentiles_2_5_97_5': np.percentile(measures, [2.5, 97.5]).tolist(),
            }
    result['artifact_hashes'] = {name: runner.digest(destination / name) for name in
        ('predictions.npz', 'shuffle_sources.npz', 'permutations.json')}
    runner.write_once(destination / 'complete.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('summarize', 'diagnose'))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--condition', default='RJ_DESC')
    parser.add_argument('--seed', type=int, default=101)
    args = parser.parse_args()
    result = summarize(args.output) if args.command == 'summarize' else diagnose(args.output, args.condition, args.seed)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
