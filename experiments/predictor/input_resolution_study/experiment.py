"""Frozen train/dev study of repeated-answer policies after M10 input resolution.

Only explicitly named, hash-bound V9 definitions are loaded; notebook cells and
their execution switches are never run. No test labels or test predictions are
read. New mapping/intro decisions mean historical weights cannot be reused.
"""
from __future__ import annotations

import argparse
import ast
import copy
import csv
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time
from collections import Counter, defaultdict

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = ROOT / 'Data/runs/hique_v10_input_resolution_20261009/experiment'
V9_NOTEBOOK = ROOT / 'experiments/predictor/interpretation_study/pipeline.ipynb'
V9_CODE_SHA256 = '71c41e91e0a3dacb095d94f07513e5d263eb34b92857aa7c2ea8271de1cd64d5'
POLICIES = ('FIRST', 'LAST', 'SAME_ROOT_CONCAT', 'SAME_ROOT_MEAN')
SEEDS = (101, 211, 307, 401, 503)
EPOCHS, BATCH_SIZE = 100, 8
DIMENSIONS = {'A': 88, 'V': 272, 'T': 768}
DEFINITIONS = {
    'digest', 'read_json', 'read_jsonl', 'write', 'write_once', 'write_records',
    'library_versions', 'union', 'validate_spans', 'visual_features', 'audio_samples',
    'feature_payload_hash', 'feature_save_npz', 'feature_span_key', 'feature_record_plan',
    'feature_runtime_signature', 'feature_check_audio', 'feature_check_visual',
    'feature_cache_matches', 'feature_extract_participant', 'extract_audio_visual',
    'length_batches', 'load_tokenizer', 'text_device', 'extract_hypothesis_text',
    'feature_validate_arrays', 'build_model', 'augment', 'metrics',
    'training_inputs_with_augmentation', '_prediction_metrics', '_two_class_metrics',
    'infer_probabilities', 'make_epoch_observer', 'verify_epoch_observations',
}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def payload_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def require_within(path, output):
    path, output = Path(path).resolve(), Path(output).resolve()
    if path != output and output not in path.parents:
        raise ValueError('Writes must remain within the new experiment directory')
    return path


def load_v9(output):
    """Allowlisted declarations only, with hash enforcement before any execution."""
    notebook = json.loads(V9_NOTEBOOK.read_text())
    cells = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
    actual = hashlib.sha256(json.dumps(cells, ensure_ascii=False).encode()).hexdigest()
    if actual != V9_CODE_SHA256:
        raise ValueError('The audited V9 notebook source has changed')
    scope, found, hashes = {}, set(), {}
    for source in cells:
        nodes = []
        for node in ast.parse(source).body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                nodes.append(node)
            elif isinstance(node, ast.FunctionDef) and node.name in DEFINITIONS:
                nodes.append(node)
                found.add(node.name)
                hashes[node.name] = hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(V9_NOTEBOOK), 'exec'), scope)
    if found != DEFINITIONS:
        raise ValueError('V9 definition allowlist is incomplete')
    scope.update(require_output=lambda path: require_within(path, output),
                 CODE_HASH=payload_hash({'experiment': digest(__file__), 'v9': actual}),
                 TEXT_DEVICE='auto')
    return scope, hashes


def load_cohort(zip_dir):
    """Explicit allowlist: this function cannot accept a test split."""
    roster, labels, sources = {}, {}, {}
    for split in ('train', 'dev'):
        path = Path(zip_dir) / (split + '_split_Depression_AVEC2017.csv')
        sources[str(path.resolve())] = digest(path)
        with path.open(newline='') as stream:
            reader = csv.DictReader(stream)
            reader.fieldnames = [field.strip() for field in reader.fieldnames]
            for row in reader:
                if not row.get('Participant_ID', '').strip():
                    continue
                pid = int(row['Participant_ID'])
                if split == 'dev' and pid in (440, 451, 458):
                    continue
                if pid in roster:
                    raise ValueError('Duplicate participant')
                label = int(row['PHQ8_Binary'])
                if label not in (0, 1):
                    raise ValueError('Invalid binary label')
                roster[pid], labels[pid] = split, label
    if Counter(roster.values()) != {'train': 107, 'dev': 32}:
        raise ValueError('Historical 107/32 cohort changed')
    if sum(labels[pid] for pid in roster if roster[pid] == 'train') != 30:
        raise ValueError('Expected 30 positive training participants')
    return roster, labels, sources


def usable(event):
    return (event.get('slot') is not None and bool(event.get('answer_text'))
            and bool(event.get('answer_intervals')) and not event.get('excluded_intro', False))


def select_events(record, policy):
    """Keep 85 topics; SAME_ROOT groups by primary occurrence, never its topic.

    FIRST/LAST apply to primary and follow-up topics. The same-root alternatives
    retain FIRST for primary questions. An orphan follow-up is never combined
    with other orphans because an unknown root is not evidence of shared context.
    """
    if policy not in POLICIES:
        raise ValueError('Unknown repeated-answer policy')
    lookup = {event['event_id']: event for event in record['events']}
    if len(lookup) != len(record['events']):
        raise ValueError('Duplicate event IDs')
    grouped = defaultdict(list)
    for event in sorted(record['events'], key=lambda event: event['question_row_id']):
        if usable(event):
            grouped[int(event['slot'])].append(event)
    selected = []
    for slot, candidates in sorted(grouped.items()):
        if not 0 <= slot < 85:
            raise ValueError('Invalid canonical slot')
        anchor = candidates[-1] if policy == 'LAST' else candidates[0]
        occurrences = [anchor]
        followup = anchor['type'] == 'Follow-up'
        root_id = anchor.get('root_primary_event_id')
        if policy.startswith('SAME_ROOT_') and followup and root_id is not None:
            occurrences = [event for event in candidates if event.get('root_primary_event_id') == root_id]
        parent = lookup.get(root_id)
        position, fallback = slot, None
        if followup:
            if parent is None or parent.get('slot') is None:
                fallback = 'missing_or_unknown_parent'
            else:
                if parent['type'] != 'Primary' or parent['question_row_id'] >= anchor['question_row_id']:
                    raise ValueError('Root must be a preceding primary event')
                position = int(parent['slot'])
        if any(event['type'] != anchor['type'] for event in occurrences):
            raise ValueError('One slot has conflicting question types')
        selected.append({'slot': slot, 'anchor_event_id': anchor['event_id'],
                         'event_ids': [event['event_id'] for event in occurrences],
                         'events': occurrences, 'position_id': position,
                         'position_fallback': fallback, 'root_primary_event_id': root_id,
                         'candidate_event_count': len(candidates)})
    return selected


def merge_slot(selection, occurrences, ns):
    parts = sorted([part for event in occurrences for part in event['answer_parts']],
                   key=lambda part: (part['spans'][0][0], part['row_id']))
    spans = ns['union']([span for part in parts for span in part['spans']])
    return {key: copy.deepcopy(value) for key, value in selection.items() if key != 'events'} | {
        'text': ' '.join(part['text'] for part in parts),
        'audio_spans': spans, 'visual_spans': spans,
        'event_ids': [event['event_id'] for event in occurrences],
        'answer_row_ids': [part['row_id'] for part in parts],
    }


def selected_row(record, slots):
    position = list(range(85))
    for slot in slots:
        position[slot['slot']] = slot['position_id']
    return {'participant_id': int(record['participant_id']), 'split': record['split'],
            'audio_duration': record['audio_duration'], 'slots': slots,
            'position_ids': position, 'question_presence': [any(s['slot'] == i for s in slots) for i in range(85)]}


def make_plans(events, roster, ns):
    by_id = {int(row['participant_id']): row for row in events}
    if len(by_id) != len(events) or not set(roster).issubset(by_id):
        raise ValueError('Missing or duplicate participant event records')
    rows = [by_id[pid] for pid in sorted(roster)]
    for row in rows:
        if row['split'] != roster[int(row['participant_id'])]:
            raise ValueError('Event split disagrees with historical cohort')
        intro_rows = {entry['row_id'] for entry in row.get('source_rows', [])
                      if entry.get('classification', '').startswith('excluded_intro')}
        for event in row['events']:
            if event['question_row_id'] in intro_rows or intro_rows.intersection(event.get('answer_row_ids', [])):
                raise ValueError('An excluded introduction survived into model events')
    plans, extraction = {}, {}
    for policy in POLICIES:
        chosen, components = [], []
        for row in rows:
            slots, occurrence_slots = [], []
            for selection in select_events(row, policy):
                slot = merge_slot(selection, selection['events'], ns)
                if policy == 'SAME_ROOT_MEAN':
                    slot['components'] = [merge_slot(selection, [event], ns) for event in selection['events']]
                    occurrence_slots.append(slot['components'])
                slots.append(slot)
            chosen.append(selected_row(row, slots))
            components.append(occurrence_slots)
        plans[policy] = chosen
        if policy != 'SAME_ROOT_MEAN':
            extraction[policy] = chosen
        else:
            maximum = max((len(group) for participant in components for group in participant), default=0)
            for number in range(maximum):
                extraction['MEAN_COMPONENT_' + str(number)] = [
                    selected_row(row, [group[number] for group in groups if number < len(group)])
                    for row, groups in zip(rows, components)]
    return plans, extraction


def mean_features(values):
    """Unweighted occurrence mean, including zero missing-video representations."""
    if len(values) == 0:
        raise ValueError('Cannot average zero occurrences')
    return np.mean(np.asarray(values, dtype=np.float32), axis=0, dtype=np.float32)


def assemble(plans, extraction, output, ns):
    target = Path(output) / 'features'
    participants = ns['feature_record_plan'](extraction)
    text_meta = ns['read_json'](target / 'text_cache.json')
    if text_meta['npz_sha256'] != digest(target / 'text_cache.npz'):
        raise ValueError('Text feature cache hash changed')
    if text_meta['identity']['records_sha256'] != ns['feature_payload_hash'](extraction):
        raise ValueError('Text feature plan mismatch')
    with np.load(target / 'text_cache.npz', allow_pickle=False) as cached:
        text_vectors = cached['encoded']
    for policy, rows in plans.items():
        arrays = {modality: np.zeros((len(rows), 85, size), dtype=np.float32) for modality, size in DIMENSIONS.items()}
        arrays.update({
            'participant_ids': np.asarray([row['participant_id'] for row in rows], dtype=np.int32),
            'split': np.asarray([row['split'] for row in rows]),
            'position_ids': np.asarray([row['position_ids'] for row in rows], dtype=np.int32),
            'question_presence': np.asarray([row['question_presence'] for row in rows], dtype=bool),
            **{'mask_' + modality: np.zeros((len(rows), 85), dtype=bool) for modality in 'AVT'},
        })
        for index, row in enumerate(rows):
            pid = row['participant_id']
            path = target / 'av_cache' / (str(pid) + '.npz')
            metadata = ns['read_json'](path.with_suffix('.json'))
            if metadata['identity']['plan'] != participants[pid] or metadata['npz_sha256'] != digest(path):
                raise ValueError('A/V feature cache binding changed')
            with np.load(path, allow_pickle=False) as cached:
                a_indices = {str(key): n for n, key in enumerate(cached['audio_keys'])}
                v_indices = {str(key): n for n, key in enumerate(cached['visual_keys'])}
                for slot in row['slots']:
                    pieces = slot.get('components', [slot])
                    ai = [a_indices[ns['feature_span_key'](piece['audio_spans'])] for piece in pieces]
                    vi = [v_indices[ns['feature_span_key'](piece['visual_spans'])] for piece in pieces]
                    ti = [text_meta['text_plan'][piece['text']]['index'] for piece in pieces]
                    column = slot['slot']
                    for modality, values in [('A', cached['A'][ai]), ('V', cached['V'][vi]), ('T', text_vectors[ti])]:
                        arrays[modality][index, column] = mean_features(values)
                    arrays['mask_A'][index, column] = arrays['mask_T'][index, column] = True
                    arrays['mask_V'][index, column] = bool(np.any(cached['mask_V'][vi]))
        ns['feature_validate_arrays'](arrays)
        path = target / (policy + '.npz')
        ns['feature_save_npz'](path, **arrays)
        ns['write'](path.with_suffix('.json'), {'policy': policy, 'sha256': digest(path),
                    'plan_sha256': payload_hash(rows), 'participants': len(rows),
                    'selected_slots': int(arrays['question_presence'].sum())})


def verify_contract(config):
    for path, expected in config['source_hashes'].items():
        if digest(path) != expected:
            raise ValueError('Frozen input/source changed: ' + path)
    for policy, expected in config['features'].items():
        if digest(Path(config['output']) / 'features' / (policy + '.npz')) != expected:
            raise ValueError('Frozen condition features changed: ' + policy)
    if config['test_labels_used'] or config['runtime']['policies'] != list(POLICIES):
        raise ValueError('Study protocol changed')


def prepare(args, ns, definition_hashes):
    output = Path(args.output).resolve()
    roster, labels, label_sources = load_cohort(args.zip_dir)
    events_path = Path(args.events).resolve()
    freeze_path = Path(args.mapping_freeze).resolve()
    if not freeze_path.is_file():
        raise ValueError('Mapping freeze is required before feature extraction')
    mapping_freeze = ns['read_json'](freeze_path)
    if mapping_freeze.get('labels_accessed') is not False:
        raise ValueError('Mapping decisions must be independent of labels')
    if mapping_freeze.get('output_hashes', {}).get(events_path.name) != digest(events_path):
        raise ValueError('Corrected events do not match the mapping freeze')
    policy_path = Path(mapping_freeze['policy_path']).resolve()
    if digest(policy_path) != mapping_freeze['policy_sha256']:
        raise ValueError('Applied mapping policy changed')
    events = ns['read_jsonl'](events_path)
    plans, extraction = make_plans(events, roster, ns)
    selected_ids = sorted(roster)
    contract = {
        'policies': list(POLICIES), 'seeds': list(SEEDS), 'epochs': EPOCHS,
        'batch_size': BATCH_SIZE, 'learning_rate': .0002, 'dropout': .5,
        'position': 'R', 'pair_aggregation': 'concat', 'pair_self_attention': True,
        'augmentation': 'static original + 2 positive copies; 10/85 joint slots zero; positions retained',
        'checkpoint': 'minimum dev categorical cross entropy',
        'selection': 'highest five-seed mean dev Macro-F1; exact tie retains earlier policy order',
        'std_ddof': 1, 'test_selection': False, 'test_evaluation': False,
        'mean': 'unweighted occurrence feature mean; zero missing V remains in denominator',
        'concat': 'concatenate participant answer waveforms/text within first root episode; visual selected-frame statistics',
        'primary_policy': 'first except LAST; same-root alternatives modify follow-up only',
        'orphan_policy': 'own-topic position fallback; never pool distinct unknown-root occurrences',
    }
    sources = {str(events_path): digest(events_path), str(freeze_path): digest(freeze_path),
               str(policy_path): digest(policy_path),
               str(Path(__file__).resolve()): digest(__file__), str(V9_NOTEBOOK): digest(V9_NOTEBOOK), **label_sources}
    preflight = {'runtime': contract, 'source_hashes': sources,
                 'v9_code_sha256': V9_CODE_SHA256, 'definition_hashes': definition_hashes,
                 'plan_sha256': payload_hash(plans), 'extraction_sha256': payload_hash(extraction),
                 'participants': {split: [pid for pid in selected_ids if roster[pid] == split] for split in ('train', 'dev')},
                 'labels': {split: [labels[pid] for pid in selected_ids if roster[pid] == split] for split in ('train', 'dev')},
                 'test_labels_used': False, 'output': str(output),
                 'mapping_audit_scope_includes_test_transcripts': True,
                 'selection_is_dev_tuned_exploratory_after_prior_test_exposure': True}
    ns['write_once'](output / 'input_contract.json', preflight)
    for policy in POLICIES:
        ns['write_records'](output / ('segments_' + policy + '.jsonl'), plans[policy])
    ns['extract_audio_visual'](extraction, output, Path(args.zip_dir))
    ns['extract_hypothesis_text'](extraction, output, Path(args.model_dir), ns['text_device']())
    assemble(plans, extraction, output, ns)
    preflight['features'] = {policy: digest(output / 'features' / (policy + '.npz')) for policy in POLICIES}
    preflight['runtime_versions'] = ns['library_versions']()
    ns['write_once'](output / 'frozen_config.json', preflight)
    verify_contract(preflight)
    return preflight


def validate_run(directory, config, ns):
    directory = Path(directory)
    result = ns['read_json'](directory / 'complete.json')
    if result['config_sha256'] != digest(Path(config['output']) / 'frozen_config.json'):
        raise ValueError('Checkpoint belongs to stale input configuration')
    for name, expected in result['artifact_hashes'].items():
        if digest(directory / name) != expected:
            raise ValueError('Saved run artifact changed: ' + name)
    for split in ('train', 'dev'):
        with np.load(directory / (split + '_predictions.npz'), allow_pickle=False) as predictions:
            if predictions['participant_ids'].tolist() != config['participants'][split]:
                raise ValueError('Saved prediction cohort changed')
            if predictions['truth'].tolist() != config['labels'][split]:
                raise ValueError('Saved labels changed')
            if ns['_two_class_metrics'](predictions['truth'], predictions['probabilities']) != result[split]:
                raise ValueError('Saved prediction metrics disagree')
    return result


def train_one(config, policy, seed, ns):
    import tensorflow as tf
    verify_contract(config)
    output = Path(config['output'])
    directory = output / 'runs' / (policy + '_seed' + str(seed))
    if (directory / 'complete.json').exists():
        return validate_run(directory, config, ns)
    directory.mkdir(parents=True, exist_ok=True)
    config_sha = digest(output / 'frozen_config.json')
    state = {'status': 'running', 'config_sha256': config_sha, 'started_unix': time.time()}
    if (directory / 'state.json').exists() and ns['read_json'](directory / 'state.json')['config_sha256'] != config_sha:
        raise ValueError('Refusing to overwrite checkpoint from different inputs')
    ns['write'](directory / 'state.json', state)
    with np.load(output / 'features' / (policy + '.npz'), allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    indices = {split: data['split'] == split for split in ('train', 'dev')}
    for split, index in indices.items():
        if data['participant_ids'][index].tolist() != config['participants'][split]:
            raise ValueError('Feature cohort changed')
    inputs = {split: [data[m][index].astype(np.float32, copy=True) for m in 'AVT']
                     + [data['position_ids'][index].astype(np.int32, copy=True)] for split, index in indices.items()}
    truth = {split: np.asarray(config['labels'][split], dtype=np.int64) for split in ('train', 'dev')}
    x, y, augmentation = ns['training_inputs_with_augmentation'](inputs['train'], truth['train'], seed, True)
    ns['write'](directory / 'augmentation.json', augmentation)
    model = restored = None
    try:
        model = ns['build_model'](seed=seed)
        if model.count_params() != 12554 or len(y) != 167:
            raise ValueError('V9 model/augmentation contract changed')
        observer = ns['make_epoch_observer'](directory, inputs['train'], truth['train'], config['participants']['train'],
                    inputs['dev'], truth['dev'], config['participants']['dev'], EPOCHS, BATCH_SIZE)
        checkpoint = directory / 'best.weights.h5'
        history = model.fit(x, tf.keras.utils.to_categorical(y, 2),
            validation_data=(inputs['dev'], tf.keras.utils.to_categorical(truth['dev'], 2)),
            epochs=EPOCHS, batch_size=BATCH_SIZE, shuffle=True, verbose=0,
            callbacks=[tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor='val_loss',
                       save_best_only=True, save_weights_only=True),
                       tf.keras.callbacks.CSVLogger(str(directory / 'history.csv')), observer])
        if len(history.history['loss']) != EPOCHS or not all(np.isfinite(v).all() for v in history.history.values()):
            raise ValueError('Incomplete or nonfinite training')
        updates = int(model.optimizer.iterations.numpy())
        if updates != int(np.ceil(len(y) / BATCH_SIZE) * EPOCHS):
            raise ValueError('Optimizer update count changed')
        model.load_weights(str(checkpoint))
        before = ns['infer_probabilities'](model, inputs['dev'], BATCH_SIZE)
        del model
        model = None
        tf.keras.backend.clear_session()
        gc.collect()
        restored = ns['build_model'](seed=seed)
        restored.load_weights(str(checkpoint))
        after = ns['infer_probabilities'](restored, inputs['dev'], BATCH_SIZE)
        np.testing.assert_allclose(before, after, rtol=0, atol=1e-7)
        ns['write'](directory / 'reload_proof.json', {'matched': True, 'max_absolute_error': float(np.max(np.abs(before-after))),
                    'checkpoint_sha256': digest(checkpoint)})
        result = {'status': 'complete', 'policy': policy, 'seed': seed, 'epochs': EPOCHS,
                  'config_sha256': config_sha, 'parameters': int(restored.count_params()),
                  'feature_sha256': config['features'][policy], 'optimizer_updates': updates,
                  'best_epoch': int(np.argmin(history.history['val_loss'])) + 1}
        for split in ('train', 'dev'):
            probability = ns['infer_probabilities'](restored, inputs[split], BATCH_SIZE)
            np.savez(directory / (split + '_predictions.npz'), participant_ids=config['participants'][split],
                     truth=truth[split], probabilities=probability, probability=probability[:, 1])
            result[split] = ns['_two_class_metrics'](truth[split], probability)
        with (directory / 'history.csv').open(newline='') as stream:
            history_rows = list(csv.DictReader(stream))
        proof = ns['verify_epoch_observations'](directory, {'runtime': {'epochs': EPOCHS},
                 'participants': config['participants'], 'labels': config['labels']}, result, history_rows)
        ns['write'](directory / 'epoch_verification.json', proof)
        verify_contract(config)
        names = ('best.weights.h5', 'history.csv', 'augmentation.json', 'reload_proof.json',
                 'train_predictions.npz', 'dev_predictions.npz', 'epoch_predictions.npz',
                 'epoch_metrics.jsonl', 'epoch_verification.json')
        result['artifact_hashes'] = {name: digest(directory / name) for name in names}
        ns['write'](directory / 'complete.json', result)
        ns['write'](directory / 'state.json', {**state, 'status': 'complete', 'finished_unix': time.time()})
        return validate_run(directory, config, ns)
    except BaseException as error:
        ns['write'](directory / 'state.json', {**state, 'status': 'failed', 'finished_unix': time.time(),
                    'error_type': type(error).__name__, 'error': str(error)})
        raise
    finally:
        del model, restored
        tf.keras.backend.clear_session()
        gc.collect()


def summarize(config, ns):
    output = Path(config['output'])
    records = [validate_run(output / 'runs' / (policy + '_seed' + str(seed)), config, ns)
               for seed in SEEDS for policy in POLICIES]
    rows = []
    for policy in POLICIES:
        values = [record for record in records if record['policy'] == policy]
        item = {'policy': policy, 'seeds': [record['seed'] for record in values], 'dev': {}}
        for name in ('macro_f1', 'weighted_f1', 'macro_precision', 'macro_recall', 'sensitivity', 'specificity', 'auroc'):
            scores = [record['dev'][name] for record in values]
            item['dev'][name] = {'values': scores, 'mean': float(np.mean(scores)), 'std': float(np.std(scores, ddof=1))}
        rows.append(item)
    winner = max(rows, key=lambda row: row['dev']['macro_f1']['mean'])['policy']
    first = next(row['dev']['macro_f1']['values'] for row in rows if row['policy'] == 'FIRST')
    contrasts = {}
    for row in rows:
        if row['policy'] == 'FIRST':
            continue
        delta = np.asarray(row['dev']['macro_f1']['values']) - np.asarray(first)
        contrasts[row['policy'] + '_minus_FIRST'] = {'paired_seed_deltas': delta.tolist(),
            'mean': float(delta.mean()), 'std': float(delta.std(ddof=1)),
            'positive_seed_count': int(np.sum(delta > 0))}
    summary = {'status': 'complete', 'runs': len(records), 'selected_by_dev': winner, 'test_used': False,
               'std_ddof': 1, 'conditions': rows, 'selection_is_exploratory': True,
               'paired_macro_f1_contrasts': contrasts,
               'config_sha256': digest(output / 'frozen_config.json')}
    ns['write'](output / 'results.json', summary)
    with (output / 'results.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['policy', 'dev_macro_f1_mean', 'dev_macro_f1_sample_std', 'seed_values'])
        for row in rows:
            value = row['dev']['macro_f1']
            writer.writerow([row['policy'], value['mean'], value['std'], json.dumps(value['values'])])
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'train', 'summarize', 'all'))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--events', type=Path, default=DEFAULT_OUTPUT.parent / 'events_M10.jsonl')
    parser.add_argument('--mapping-freeze', type=Path, default=DEFAULT_OUTPUT.parent / 'application_summary.json')
    parser.add_argument('--zip-dir', type=Path, default=ROOT / 'Data/DAIC-WOZ')
    parser.add_argument('--model-dir', type=Path, default=ROOT / '.tmp/hique_weights/roberta-base')
    args = parser.parse_args()
    for key, value in {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TF_NUM_INTRAOP_THREADS': '2',
                       'TF_NUM_INTEROP_THREADS': '2', 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1',
                       'TF_CPP_MIN_LOG_LEVEL': '2'}.items():
        os.environ[key] = value
    ns, definition_hashes = load_v9(args.output)
    if args.command in ('prepare', 'all'):
        prepare(args, ns, definition_hashes)
    if args.command in ('train', 'all'):
        config = ns['read_json'](args.output / 'frozen_config.json')
        for seed in SEEDS:
            for policy in POLICIES:
                print('Training', policy, seed, flush=True)
                train_one(config, policy, seed, ns)
    if args.command in ('summarize', 'train', 'all'):
        config = ns['read_json'](args.output / 'frozen_config.json')
        verify_contract(config)
        summarize(config, ns)


if __name__ == '__main__':
    main()
