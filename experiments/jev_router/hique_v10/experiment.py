"""Frozen V10 LAST router training, with paired inputs and initialization.

No API client, credential, feature extraction, or test-set reader is imported.
Preparation freezes local inputs; training requires a matching preflight file.
Completed runs are verified and reused, and incomplete runs are never replaced.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / 'Data/runs/hique_jev_serialization_v1'
BASELINE_MANIFEST = ROOT / 'experiments/hique/paper_baseline_2026-10-10.json'
V10_SOURCE = ROOT / 'experiments/hique/v10_input_resolution_study/experiment.py'
V10_SHA256 = '2152d2149c1c3240ef51feb41e87511a81c2707d9a6586318809c856199334f0'
JEV_CONTRACT = ROOT / 'experiments/jev_router/jev_contract_2026-10-10.json'
GAIN_VALIDATION_POLICY = 'exact_or_two_decimal_interval_consistent_v1'
CONDITIONS = ('R0', 'RL_DESC', 'RJ_DESC', 'HJ_DESC', 'RJ_NUM')
SEEDS = (101, 211, 307, 401, 503)
EPOCHS, BATCH_SIZE = 100, 8
CONTRASTS = (('RJ_DESC', 'RL_DESC'), ('RJ_DESC', 'R0'), ('RJ_DESC', 'RJ_NUM'))


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def array_hash(array):
    array = np.ascontiguousarray(array)
    value = hashlib.sha256(str(array.dtype).encode() + str(array.shape).encode())
    value.update(array.tobytes())
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.writing')
    temporary.write_text(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def write_once(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise ValueError('Frozen artifact already differs: ' + str(path))
    else:
        write_json(path, value)


def save_array_once(path, value):
    path = Path(path)
    if path.exists():
        if not np.array_equal(np.load(path, allow_pickle=False), value):
            raise ValueError('Frozen array already differs: ' + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, value, allow_pickle=False)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def audited_v9(output):
    if digest(V10_SOURCE) != V10_SHA256:
        raise ValueError('Audited V10 declaration loader changed')
    module = load_module('hique_router_audited_v10', V10_SOURCE)
    return module.load_v9(output)


def require_private_output(path):
    path = Path(path).resolve()
    private = (ROOT / 'Data/runs').resolve()
    if private not in path.parents:
        raise ValueError('Experiment output must be a new directory under Data/runs')
    protected = ROOT / read_json(BASELINE_MANIFEST)['baseline_output']
    if path == protected or protected in path.parents or path in protected.parents:
        raise ValueError('The frozen baseline directory cannot be an output')
    return path


def _archive(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


def validate_sidecar_alignment(data, sidecar, name):
    for field in ('participant_ids', 'split'):
        if field not in sidecar or not np.array_equal(sidecar[field], data[field]):
            raise ValueError(name + ': participant/split ordering differs')


def validate_gains(data, common_eligible, saved, name):
    validate_sidecar_alignment(data, saved, name)
    expected = common_eligible.shape
    if not np.array_equal(saved.get('eligible'), common_eligible):
        raise ValueError(name + ': common serialization eligibility differs')
    gains = np.asarray(saved.get('gains'), dtype=np.float32)
    active = np.asarray(saved.get('active'))
    if active.shape != expected or active.dtype != np.dtype(bool):
        raise ValueError(name + ': boolean active mask required')
    if np.any(active & ~common_eligible):
        raise ValueError(name + ': API active mask exceeds common eligibility')
    if gains.shape != expected + (3,) or not np.isfinite(gains).all():
        raise ValueError(name + ': expected finite AVT gains')
    if np.any((gains < 0) | (gains > 3)) or not np.allclose(gains.sum(axis=-1), 3, rtol=0, atol=1e-5):
        raise ValueError(name + ': gain values or modality normalization differs')
    if not np.array_equal(gains[~active], np.ones_like(gains[~active])):
        raise ValueError(name + ': inactive/fallback gains must be exactly neutral')
    if 'modality_order' in saved and saved['modality_order'].tolist() != list('AVT'):
        raise ValueError(name + ': gains must use AVT modality order')
    return gains, active


def validate_gain_manifest(gain_path, variant, sidecar_manifest, protocol, data,
                           common_eligible, contract_path=JEV_CONTRACT):
    """Verify a complete judgment corpus, not merely a matching gain shape.

    All acceptance statistics are recomputed from the complete eligible train
    population. The dev-inclusive rate is reported separately and cannot replace
    the train success threshold. No credentials or provider client are loaded.
    """
    gain_path = Path(gain_path).resolve()
    if variant not in ('DESC', 'NUM'):
        raise ValueError('Unknown gain serialization variant')
    identity_fields = ('transport', 'endpoint', 'request_model', 'response_model')
    configured = protocol.get('provider_metadata', {})
    if any(not isinstance(configured.get(name), str) or not configured[name]
           for name in identity_fields):
        raise ValueError('Protocol must pin provider transport, endpoint and exact models')
    identity = {name: configured[name] for name in identity_fields}
    if identity['transport'] not in ('typesafe', 'openrouter'):
        raise ValueError('Unregistered provider transport')
    expected_contract = {
        'provider': identity['transport'], 'variant': variant, 'pilot': False,
        'records_sha256': sidecar_manifest['records_sha256'],
        'contract_sha256': digest(contract_path), 'validation_policy': GAIN_VALIDATION_POLICY,
        'response_model': identity['response_model'],
    }
    metadata_path = gain_path.with_suffix('.json')
    metadata = read_json(metadata_path)
    actual_contract = metadata.get('contract', {})
    if actual_contract != expected_contract or actual_contract.get('pilot') is not False:
        raise ValueError(variant + ': gain manifest contract/serialization/provenance differs')
    actual_identity = metadata.get('provider_metadata', {})
    if any(actual_identity.get(name) != identity[name] for name in identity_fields):
        raise ValueError(variant + ': provider/model identity differs from protocol')
    gains_hash = digest(gain_path)
    if metadata.get('npz_sha256') != gains_hash:
        raise ValueError(variant + ': gain manifest NPZ hash differs')
    report_path = gain_path.parent / ('corpus_' + identity['transport'] + '_' + variant + '.json')
    report = read_json(report_path)
    if report.get('status') != 'complete' or report.get('contract') != expected_contract:
        raise ValueError(variant + ': corpus is incomplete or belongs to another contract')
    if report.get('gains_sha256') != gains_hash or Path(report.get('gains_path', '')).resolve() != gain_path:
        raise ValueError(variant + ': corpus gain artifact differs')
    common_eligible = np.asarray(common_eligible)
    ids, splits = np.asarray(data['participant_ids']), np.asarray(data['split'])
    if (common_eligible.dtype != np.dtype(bool) or common_eligible.shape != (len(ids), 85)
            or len(np.unique(ids)) != len(ids) or splits.shape != ids.shape
            or not np.isin(splits, ['train', 'dev']).all()):
        raise ValueError('Expected unique train/dev roster with boolean serialization eligibility')
    arrays = _archive(gain_path)
    gains, active = validate_gains(data, common_eligible, arrays, variant)
    lookup = {int(pid): row for row, pid in enumerate(ids)}
    expected_keys = {(int(ids[row]), int(slot)) for row, slot in np.argwhere(common_eligible)}
    entries = metadata.get('entries')
    if not isinstance(entries, list) or len(entries) != len(expected_keys):
        raise ValueError(variant + ': gain entries do not cover the complete eligible cohort')
    seen = set()
    successful = np.zeros_like(common_eligible)
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(variant + ': invalid gain entry')
        pid, slot = entry.get('participant_id'), entry.get('slot')
        if type(pid) is not int or type(slot) is not int:
            raise ValueError(variant + ': gain entry must use integer participant/slot keys')
        key = (pid, slot)
        if key in seen or key not in expected_keys:
            raise ValueError(variant + ': duplicate or ineligible gain entry')
        seen.add(key)
        request_hash = entry.get('request_hash')
        if not isinstance(request_hash, str) or re.fullmatch(r'[0-9a-f]{64}', request_hash) is None:
            raise ValueError(variant + ': invalid request hash in gain entry')
        status, reason = entry.get('status'), entry.get('fallback_reason')
        if status not in ('success', 'failure') or 'fallback_reason' not in entry:
            raise ValueError(variant + ': invalid gain entry status/fallback')
        if status == 'success' and reason not in (None, 'not_assessable', 'zero_score_sum'):
            raise ValueError(variant + ': successful response has an unknown fallback reason')
        if status == 'failure' and (not isinstance(reason, str) or not reason):
            raise ValueError(variant + ': failed response must record its fallback reason')
        row = lookup[pid]
        expected_active = status == 'success' and reason is None
        if bool(active[row, slot]) != expected_active:
            raise ValueError(variant + ': entry status/fallback disagrees with array active mask')
        successful[row, slot] = status == 'success'
    if seen != expected_keys:
        raise ValueError(variant + ': incomplete eligible gain entries')
    nonneutral = np.max(np.abs(gains - 1.), axis=-1) > 1e-6
    counts = {}
    for split in ('train', 'dev', 'all'):
        take = np.ones(len(ids), bool) if split == 'all' else splits == split
        selected = common_eligible[take]
        eligible_count = int(selected.sum())
        successes = int(successful[take].sum())
        count = int((nonneutral[take] & selected).sum())
        rate = successes / eligible_count if eligible_count else 0.
        counts[split] = {
            'eligible_qa': eligible_count, 'schema_successes': successes,
            'schema_success_rate': rate, 'schema_success_at_least_95_percent': rate >= .95,
            'active_qa': int(active[take].sum()), 'nonneutral_qa': count,
        }
    expected_report = {
        'requests': counts['all']['eligible_qa'], 'schema_successes': counts['all']['schema_successes'],
        'joint_assessable_and_nonzero': counts['all']['active_qa'],
        'nonneutral_gains': counts['all']['nonneutral_qa'],
        'train_nonneutral_gains': counts['train']['nonneutral_qa'],
    }
    if any(report.get(name) != value for name, value in expected_report.items()):
        raise ValueError(variant + ': corpus summary counts disagree with full gain entries')
    reported_rate = report.get('schema_success_rate')
    if (not isinstance(reported_rate, (int, float)) or not np.isfinite(reported_rate)
            or not np.isclose(reported_rate, counts['all']['schema_success_rate'], rtol=0, atol=1e-12)):
        raise ValueError(variant + ': corpus success rate disagrees with full gain entries')
    if not counts['train']['schema_success_at_least_95_percent']:
        raise ValueError(variant + ': full eligible train schema success rate is below 0.95')
    if counts['train']['nonneutral_qa'] < 1:
        raise ValueError(variant + ': all training gains neutral; record non-intervention instead of fitting')
    return {
        'status': 'passed', 'variant': variant, 'contract': expected_contract,
        'provider_metadata': identity, 'counts': counts,
        'exact_eligible_entry_coverage': True, 'entry_array_fallback_consistency': True,
        'training_acceptance': 'eligible train schema success >=0.95 and nonneutral train QA >=1',
        'artifact_hashes': {str(path): digest(path) for path in (gain_path, metadata_path, report_path)},
    }


def load_split_inputs(config, condition):
    if condition not in config['runtime']['conditions']:
        raise ValueError('Unregistered condition')
    data = _archive(config['features_npz'])
    common = _archive(config['eligibility_npz'])
    validate_sidecar_alignment(data, common, 'eligibility')
    eligible = np.asarray(common['eligible'])
    if eligible.dtype != np.dtype(bool) or eligible.shape != (len(data['participant_ids']), 85):
        raise ValueError('Expected boolean participant-by-85 eligibility')
    observed = data['question_presence'].copy()
    for modality in 'AVT':
        observed &= data['mask_' + modality]
    if np.any(eligible & ~observed):
        raise ValueError('Serialization eligibility includes unobserved modalities')
    active = np.zeros_like(eligible)
    if condition == 'RL_DESC':
        side = _archive(config['descriptor_npz'])
        validate_sidecar_alignment(data, side, 'descriptor')
        descriptor = np.asarray(side['descriptor'], dtype=np.float32)
        if descriptor.shape != eligible.shape + (768,) or not np.isfinite(descriptor).all():
            raise ValueError('RL descriptor extraction is incomplete/nonfinite')
        if 'eligible' in side and not np.array_equal(side['eligible'], eligible):
            raise ValueError('RL common eligibility differs')
        # No API active/assessability flag is read on the learned-gate path.
        extras = [np.where(eligible[..., None], descriptor, 0).astype(np.float32), eligible.astype(np.float32)]
    elif condition == 'R0':
        extras = [np.ones(eligible.shape + (3,), dtype=np.float32)]
    else:
        kind = 'NUM' if condition == 'RJ_NUM' else 'DESC'
        saved = _archive(config['gains_npz'][kind])
        gains, active = validate_gains(data, eligible, saved, kind)
        extras = [gains]
    inputs, truth, sidecars = {}, {}, {}
    if set(data['split'].tolist()) != {'train', 'dev'} or len(np.unique(data['participant_ids'])) != len(data['participant_ids']):
        raise ValueError('Expected unique train/dev participants only')
    for split in ('train', 'dev'):
        take = data['split'] == split
        if data['participant_ids'][take].tolist() != config['participants'][split]:
            raise ValueError('Feature participant ordering differs from frozen labels')
        inputs[split] = [data[m][take].astype(np.float32, copy=True) for m in 'AVT']
        inputs[split] += [data['position_ids'][take].astype(np.int32, copy=True)]
        inputs[split] += [value[take].copy() for value in extras]
        truth[split] = np.asarray(config['labels'][split], dtype=np.int64)
        if len(truth[split]) != int(take.sum()) or not np.isin(truth[split], [0, 1]).all():
            raise ValueError('Frozen labels are not aligned binary participant labels')
        if any(not np.isfinite(value).all() for value in inputs[split]):
            raise ValueError('Nonfinite predictor inputs')
        sidecars[split] = {'eligible': eligible[take], 'active': active[take]}
    return inputs, truth, sidecars


def augment_inputs(inputs, labels, seed, condition, slots_to_mask=10):
    """Repeat positive participants twice; mask every content sidecar jointly."""
    labels = np.asarray(labels, dtype=np.int64)
    expected_inputs = 6 if condition == 'RL_DESC' else 5
    if len(inputs) != expected_inputs or any(len(value) != len(labels) for value in inputs):
        raise ValueError('Condition input count or participant alignment differs')
    if not np.isin(labels, [0, 1]).all() or not 0 <= slots_to_mask <= 85:
        raise ValueError('Invalid labels or number of masked slots')
    sources = np.tile(np.flatnonzero(labels == 1), 2)
    arrays = [np.concatenate([value, value[sources].copy()]) for value in inputs]
    rng, removed = np.random.default_rng(seed), []
    for number in range(len(sources)):
        slots = rng.choice(85, slots_to_mask, replace=False)
        row = len(labels) + number
        for modality in range(3):
            arrays[modality][row, slots] = 0
        if condition == 'RL_DESC':
            arrays[4][row, slots] = 0
            arrays[5][row, slots] = 0
        else:
            arrays[4][row, slots] = 1
        removed.append(slots.tolist())
    metadata = {'seed': int(seed), 'source_train_indices': sources.tolist(),
                'removed_slots': removed, 'enabled': True}
    return arrays, np.concatenate([labels, labels[sources]]), metadata


def sample_schedule(seed, samples, epochs=EPOCHS):
    rng = np.random.default_rng(int(seed) + 1000000)
    return np.asarray([rng.permutation(samples) for _ in range(epochs)], dtype=np.int64)


def make_dataset(inputs, labels, schedule, batch_size=BATCH_SIZE):
    """Explicit permutations give every arm the same batches, including tails."""
    import tensorflow as tf
    targets = tf.keras.utils.to_categorical(labels, 2).astype(np.float32)

    def batches():
        for permutation in schedule:
            for start in range(0, len(permutation), batch_size):
                take = permutation[start:start + batch_size]
                yield tuple(array[take] for array in inputs), targets[take]

    signature = tuple(tf.TensorSpec((None,) + value.shape[1:], tf.as_dtype(value.dtype)) for value in inputs)
    dataset = tf.data.Dataset.from_generator(batches, output_signature=(signature, tf.TensorSpec((None, 2), tf.float32)))
    options = tf.data.Options()
    options.experimental_deterministic = True
    options.experimental_threading.private_threadpool_size = 2
    options.experimental_threading.max_intra_op_parallelism = 1
    return dataset.with_options(options)


def weight_records(model):
    return [{'name': weight.name, 'shape': weight.shape.as_list(), 'sha256': array_hash(weight.numpy())}
            for weight in model.weights]


def verify_contract(config):
    if config.get('test_labels_used') is not False:
        raise ValueError('Test access is outside this experiment')
    runtime = config['runtime']
    if (runtime['seeds'] != list(SEEDS) or runtime['epochs'] != EPOCHS
            or runtime['batch_size'] != BATCH_SIZE or runtime['conditions'] != list(CONDITIONS)
            or runtime['learning_rate'] != .0002 or runtime['dropout'] != .5):
        raise ValueError('Frozen training contract differs')
    for group in ('source_hashes', 'artifact_hashes'):
        for path, expected in config[group].items():
            relative = config.get('relocatable_code_sources', {}).get(path)
            actual = ROOT / relative if relative else Path(path)
            if digest(actual) != expected:
                raise ValueError('Frozen ' + group + ' changed: ' + str(actual))


def prepare(args):
    import tensorflow as tf
    output = require_private_output(args.output)
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / 'frozen_config.json'
    if frozen.exists():
        config = read_json(frozen)
        verify_contract(config)
        return config
    baseline = read_json(BASELINE_MANIFEST)
    for relative, expected in baseline['frozen_baseline_artifact_sha256'].items():
        if digest(ROOT / relative) != expected:
            raise ValueError('Preserved baseline artifact changed: ' + relative)
    baseline_output = ROOT / baseline['baseline_output']
    prior = read_json(baseline_output / 'frozen_config.json')
    sidecar = Path(args.sidecar).resolve()
    sidecar_manifest_path = sidecar / 'sidecar_manifest.json'
    sidecar_manifest = read_json(sidecar_manifest_path)
    expected_feature = digest(baseline_output / 'features/LAST.npz')
    if sidecar_manifest.get('status') != 'complete' or sidecar_manifest['source_hashes']['features'] != expected_feature:
        raise ValueError('Serialization sidecar was built from different/incomplete features')
    sidecar_artifacts = []
    for name in ('records', 'eligible', 'reference'):
        path = Path(sidecar_manifest[name + '_path']).resolve()
        if digest(path) != sidecar_manifest[name + '_sha256']:
            raise ValueError('Serialization provenance changed: ' + name)
        sidecar_artifacts.append(path)
    if Path(sidecar_manifest['eligible_path']).resolve() != sidecar / 'eligibility.npz':
        raise ValueError('Serialization eligibility path differs from the requested sidecar')
    descriptor_manifest_path = sidecar / 'descriptor_DESC.json'
    descriptor_manifest = read_json(descriptor_manifest_path)
    if descriptor_manifest.get('status') != 'complete' or descriptor_manifest.get('frozen') is not True:
        raise ValueError('Frozen descriptor extraction is incomplete')
    if (descriptor_manifest['binding']['records_sha256'] != sidecar_manifest['records_sha256']
            or descriptor_manifest['binding']['eligible_sha256'] != sidecar_manifest['eligible_sha256']
            or descriptor_manifest['binding']['model_files'] != sidecar_manifest['model_files']
            or descriptor_manifest['binding']['serialize_sha256'] != digest(HERE / 'serialize.py')
            or descriptor_manifest['npz_sha256'] != digest(sidecar / 'descriptor_DESC.npz')):
        raise ValueError('Descriptor embeddings differ from the common serialized evidence')
    if args.protocol is None:
        raise ValueError('Preparation requires an explicit provider/model-pinned protocol')
    source_protocol = read_json(args.protocol)
    config = {
        'schema_version': 1, 'output': str(output), 'code_root': str(ROOT),
        'baseline_manifest': str(BASELINE_MANIFEST),
        'features_npz': str(baseline_output / 'features/LAST.npz'),
        'eligibility_npz': str(sidecar / 'eligibility.npz'),
        'descriptor_npz': str(sidecar / 'descriptor_DESC.npz'),
        'gains_npz': {'DESC': str(Path(args.gains_desc).resolve()), 'NUM': str(Path(args.gains_num).resolve())},
        'participants': prior['participants'], 'labels': prior['labels'],
        'runtime': {'conditions': list(CONDITIONS), 'seeds': list(SEEDS), 'epochs': EPOCHS,
            'batch_size': BATCH_SIZE, 'learning_rate': .0002, 'dropout': .5,
            'checkpoint': 'first minimum dev categorical cross entropy',
            'augmentation': 'static original + two positive copies; ten joint slots zero; position retained; removed sidecars neutral',
            'contrasts': [list(pair) for pair in CONTRASTS]},
        'bootstrap': {'replicates': 10000, 'seed': 20261010},
        'diagnostics': {'replicates': 100, 'seed': 20261010, 'modes': ['QA', 'TOPIC', 'UNIFORM']},
        'provider_metadata': source_protocol.get('provider_metadata', {}),
        'external_protocol': source_protocol, 'sidecar_manifest': str(sidecar_manifest_path),
        'test_labels_used': False, 'std_ddof': 1,
        'dev_selected_exploratory_after_prior_exposure': True,
    }
    ns, definition_hashes = audited_v9(output)
    config['definition_hashes'] = definition_hashes
    config['versions'] = {'python': platform.python_version(), **ns['library_versions']()}
    config['runtime_environment'] = {name: os.environ.get(name) for name in (
        'CUDA_VISIBLE_DEVICES', 'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS',
        'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'TF_DETERMINISTIC_OPS')}
    config['physical_devices'] = [str(device) for device in tf.config.list_physical_devices()]
    common_sidecar = _archive(config['eligibility_npz'])
    with np.load(config['features_npz'], allow_pickle=False) as saved:
        data = {name: saved[name] for name in ('participant_ids', 'split')}
    validate_sidecar_alignment(data, common_sidecar, 'eligibility')
    config['gain_corpus_validation'] = {
        variant: validate_gain_manifest(path, variant, sidecar_manifest, source_protocol,
            data, common_sidecar['eligible'])
        for variant, path in config['gains_npz'].items()
    }
    source_paths = list(HERE.glob('*.py')) + [V10_SOURCE, JEV_CONTRACT,
        ROOT / 'experiments/hique/v9_interpretation_study/pipeline.ipynb']
    if args.protocol:
        source_paths.append(Path(args.protocol).resolve())
    config['source_hashes'] = {str(path): digest(path) for path in source_paths}
    config['relocatable_code_sources'] = {str(path): str(path.relative_to(ROOT)) for path in source_paths
                                        if ROOT in path.parents and path.suffix in ('.py', '.ipynb')}
    artifact_paths = [BASELINE_MANIFEST, baseline_output / 'frozen_config.json', sidecar_manifest_path,
        descriptor_manifest_path,
        *sidecar_artifacts,
        Path(config['features_npz']), Path(config['eligibility_npz']), Path(config['descriptor_npz']),
        *[Path(path) for path in config['gains_npz'].values()]]
    config['artifact_hashes'] = {str(path): digest(path) for path in artifact_paths}
    for validation in config['gain_corpus_validation'].values():
        config['artifact_hashes'].update(validation['artifact_hashes'])
    split_inputs = {condition: load_split_inputs(config, condition) for condition in CONDITIONS}
    for condition, (inputs, labels, _) in split_inputs.items():
        if len(labels['train']) != 107 or len(labels['dev']) != 32 or labels['train'].sum() != 30:
            raise ValueError('Frozen cohort must be train107/dev32 with 30 train positives')
        if condition in ('RJ_DESC', 'RJ_NUM'):
            gains = inputs['train'][-1]
            if not np.any(np.max(np.abs(gains - 1), axis=-1) > 1e-6):
                raise ValueError(condition + ': all training gains neutral; record non-intervention instead of fitting')
    module = load_module('hique_router_preflight_model', HERE / 'model.py')
    controls = output / 'controls'
    for seed in SEEDS:
        common_inputs = common_weights = replacement_weights = None
        for condition in CONDITIONS:
            inputs, labels, _ = split_inputs[condition]
            augmented, targets, metadata = augment_inputs(inputs['train'], labels['train'], seed, condition)
            if len(targets) != 167:
                raise ValueError('Expected exactly 167 augmented rows')
            original_metadata = read_json(baseline_output / 'runs' / ('LAST_seed' + str(seed)) / 'augmentation.json')
            if metadata != original_metadata:
                raise ValueError('Augmentation indices differ from preserved V10')
            reference_arrays, reference_labels, reference_metadata = ns['training_inputs_with_augmentation'](
                inputs['train'][:4], labels['train'], seed, True)
            if reference_metadata != metadata or not np.array_equal(targets, reference_labels):
                raise ValueError('Augmentation semantics differ from the audited V9 function')
            for actual, expected in zip(augmented[:4], reference_arrays):
                np.testing.assert_array_equal(actual, expected)
            payload = {name: array_hash(array) for name, array in zip(('A', 'V', 'T', 'position_ids'), augmented[:4])}
            if common_inputs is None:
                common_inputs = payload
            elif common_inputs != payload:
                raise ValueError('Conditions have different augmented predictor inputs')
            write_once(controls / ('seed' + str(seed) + '_augmentation.json'), metadata)
            model = module.build_model(condition=condition, seed=seed)
            shared = module.shared_weight_map(model)
            # Compare only the intersection with the R trunk: H also has cross blocks.
            if common_weights is None:
                common_weights = {name: array_hash(value) for name, value in shared.items()
                                  if not name.startswith('depression/')}
            for name, expected in common_weights.items():
                if name not in shared or array_hash(shared[name]) != expected:
                    raise ValueError('Common initialization differs: ' + condition + '/' + name)
            if condition != 'HJ_DESC':
                full = {name: array_hash(value) for name, value in shared.items()}
                if replacement_weights is None:
                    replacement_weights = full
                elif full != replacement_weights:
                    raise ValueError('Replacement arms do not share the same head initialization')
            write_once(controls / (condition + '_seed' + str(seed) + '_initial_weights.json'), {
                'weights': weight_records(model), 'parameters': module.parameter_report(model),
                'augmented_predictor_sha256': payload,
                'sidecar_sha256': [array_hash(value) for value in augmented[4:]],
            })
            del model
            tf.keras.backend.clear_session()
            gc.collect()
        save_array_once(controls / ('seed' + str(seed) + '_schedule.npy'), sample_schedule(seed, 167))
    config['artifact_hashes'].update({str(path): digest(path) for path in controls.iterdir() if path.is_file()})
    write_once(frozen, config)
    verify_contract(config)
    return config


def verify_release(path, config, condition=None):
    if path is None:
        raise ValueError('Training requires the root-issued preflight release')
    release = read_json(path)
    if release.get('status') not in ('passed', 'ready', 'released'):
        raise ValueError('Preflight has not passed')
    if release.get('config_sha256') != digest(Path(config['output']) / 'frozen_config.json'):
        raise ValueError('Preflight refers to a different frozen experiment')
    if condition is not None and condition not in release.get('conditions', list(CONDITIONS)):
        raise ValueError('Condition was not released for training')


def validate_run(directory, config):
    directory = Path(directory)
    result = read_json(directory / 'complete.json')
    if result['config_sha256'] != digest(Path(config['output']) / 'frozen_config.json'):
        raise ValueError('Saved run belongs to a different frozen contract')
    if result['condition'] not in CONDITIONS or result['seed'] not in SEEDS:
        raise ValueError('Saved run has an unregistered condition/seed')
    for name, expected in result['artifact_hashes'].items():
        if digest(directory / name) != expected:
            raise ValueError('Saved run artifact changed: ' + name)
    evaluation = load_module('hique_router_saved_metrics', HERE / 'evaluate.py')
    for split in ('train', 'dev'):
        with np.load(directory / (split + '_predictions.npz'), allow_pickle=False) as saved:
            if saved['participant_ids'].tolist() != config['participants'][split] or saved['truth'].tolist() != config['labels'][split]:
                raise ValueError('Saved participant prediction alignment changed')
            if evaluation.metrics(saved['truth'], saved['probabilities']) != result[split]:
                raise ValueError('Saved metrics disagree with saved probabilities')
            np.testing.assert_array_equal(saved['probability'], saved['probabilities'][:, 1])
    return result


def train_one(config, condition, seed, release=None):
    import tensorflow as tf
    verify_contract(config)
    verify_release(release, config, condition)
    if condition not in CONDITIONS or seed not in SEEDS:
        raise ValueError('Run outside the registered experiment')
    output = Path(config['output'])
    directory = output / 'runs' / (condition + '_seed' + str(seed))
    if (directory / 'complete.json').exists():
        return validate_run(directory, config)
    if directory.exists() and any(directory.iterdir()):
        raise ValueError('Incomplete run must be archived before retry; will not overwrite: ' + str(directory))
    ns, _ = audited_v9(output)
    if config['versions'] != {'python': platform.python_version(), **ns['library_versions']()}:
        raise ValueError('Frozen numerical library versions changed')
    module = load_module('hique_router_training_model', HERE / 'model.py')
    evaluation = load_module('hique_router_training_metrics', HERE / 'evaluate.py')
    inputs, truth, _ = load_split_inputs(config, condition)
    augmented, targets, metadata = augment_inputs(inputs['train'], truth['train'], seed, condition)
    if metadata != read_json(output / 'controls' / ('seed' + str(seed) + '_augmentation.json')):
        raise ValueError('Actual augmentation differs from the paired control')
    expected = read_json(output / 'controls' / (condition + '_seed' + str(seed) + '_initial_weights.json'))
    if [array_hash(value) for value in augmented[4:]] != expected['sidecar_sha256']:
        raise ValueError('Masked training sidecars differ from preflight')
    schedule = np.load(output / 'controls' / ('seed' + str(seed) + '_schedule.npy'), allow_pickle=False)
    if not np.array_equal(schedule, sample_schedule(seed, len(targets))):
        raise ValueError('Frozen minibatch order changed')
    directory.mkdir(parents=True, exist_ok=True)
    state = {'status': 'running', 'condition': condition, 'seed': seed,
        'started_unix': time.time(), 'config_sha256': digest(output / 'frozen_config.json')}
    write_json(directory / 'state.json', state)
    write_once(directory / 'augmentation.json', metadata)
    write_once(directory / 'sample_order.json', {'schedule_sha256': array_hash(schedule),
        'epochs': EPOCHS, 'samples_per_epoch': len(targets), 'batch_size': BATCH_SIZE,
        'source_participant_indices': list(range(len(truth['train']))) + metadata['source_train_indices']})
    model = restored = None
    try:
        model = module.build_model(condition=condition, seed=seed)
        if weight_records(model) != expected['weights']:
            raise ValueError('Fit initialization differs from frozen preflight')
        observer = ns['make_epoch_observer'](directory, inputs['train'], truth['train'], config['participants']['train'],
            inputs['dev'], truth['dev'], config['participants']['dev'], EPOCHS, BATCH_SIZE)
        checkpoint = directory / 'best.weights.h5'
        steps = int(np.ceil(len(targets) / BATCH_SIZE))
        history = model.fit(make_dataset(augmented, targets, schedule), steps_per_epoch=steps,
            validation_data=(inputs['dev'], tf.keras.utils.to_categorical(truth['dev'], 2)),
            epochs=EPOCHS, batch_size=BATCH_SIZE, shuffle=False, verbose=0,
            callbacks=[tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor='val_loss',
                save_best_only=True, save_weights_only=True),
                tf.keras.callbacks.CSVLogger(str(directory / 'history.csv')), observer])
        if len(history.history['loss']) != EPOCHS or not all(np.isfinite(value).all() for value in history.history.values()):
            raise ValueError('Incomplete or nonfinite training')
        updates = int(model.optimizer.iterations.numpy())
        if updates != steps * EPOCHS:
            raise ValueError('Unexpected optimizer update count')
        model.load_weights(str(checkpoint))
        before = ns['infer_probabilities'](model, inputs['dev'], BATCH_SIZE)
        del model
        model = None
        tf.keras.backend.clear_session()
        gc.collect()
        restored = module.build_model(condition=condition, seed=seed)
        restored.load_weights(str(checkpoint))
        after = ns['infer_probabilities'](restored, inputs['dev'], BATCH_SIZE)
        np.testing.assert_allclose(before, after, rtol=0, atol=1e-7)
        write_once(directory / 'reload_proof.json', {'matched': True,
            'max_absolute_error': float(np.max(np.abs(before - after))), 'checkpoint_sha256': digest(checkpoint)})
        result = {'status': 'complete', 'condition': condition, 'seed': seed, 'epochs': EPOCHS,
            'config_sha256': state['config_sha256'], 'parameters': module.parameter_report(restored),
            'optimizer_updates': updates, 'sample_schedule_sha256': array_hash(schedule),
            'best_epoch': int(np.argmin(history.history['val_loss'])) + 1,
            'provider_metadata': config['provider_metadata'] if condition not in ('R0', 'RL_DESC') else {}}
        for split in ('train', 'dev'):
            probability = ns['infer_probabilities'](restored, inputs[split], BATCH_SIZE)
            np.savez(directory / (split + '_predictions.npz'), participant_ids=config['participants'][split],
                truth=truth[split], probabilities=probability, probability=probability[:, 1])
            result[split] = evaluation.metrics(truth[split], probability)
        with (directory / 'history.csv').open(newline='') as stream:
            history_rows = list(csv.DictReader(stream))
        proof = ns['verify_epoch_observations'](directory, {'runtime': {'epochs': EPOCHS},
            'participants': config['participants'], 'labels': config['labels']}, result, history_rows)
        observed = ns['read_jsonl'](directory / 'epoch_metrics.jsonl')
        ce_error = max(abs(float(history_rows[index]['val_loss']) - observed[index]['dev']['categorical_cross_entropy'])
                       for index in range(EPOCHS))
        if ce_error > 1e-5:
            raise ValueError('Checkpoint monitor differs from independently recomputed dev CE')
        proof['maximum_history_vs_observed_dev_ce_error'] = ce_error
        write_once(directory / 'epoch_verification.json', proof)
        verify_contract(config)
        names = ('best.weights.h5', 'history.csv', 'augmentation.json', 'sample_order.json',
            'reload_proof.json', 'train_predictions.npz', 'dev_predictions.npz',
            'epoch_predictions.npz', 'epoch_metrics.jsonl', 'epoch_verification.json')
        result['artifact_hashes'] = {name: digest(directory / name) for name in names}
        result['duration_seconds'] = time.time() - state['started_unix']
        write_once(directory / 'complete.json', result)
        write_json(directory / 'state.json', {**state, 'status': 'complete', 'finished_unix': time.time()})
        print(json.dumps({'finished': directory.name, 'seconds': result['duration_seconds'],
                          'dev_macro_f1': result['dev']['macro_f1']}), flush=True)
        return validate_run(directory, config)
    except BaseException as error:
        write_json(directory / 'state.json', {**state, 'status': 'failed', 'finished_unix': time.time(),
            'error_type': type(error).__name__, 'error': str(error)})
        raise
    finally:
        del model, restored
        tf.keras.backend.clear_session()
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'train', 'verify'))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--sidecar', type=Path)
    parser.add_argument('--gains-desc', type=Path)
    parser.add_argument('--gains-num', type=Path)
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--release', type=Path)
    parser.add_argument('--condition', choices=CONDITIONS)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    args = parser.parse_args()
    for name, value in {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
        'TF_NUM_INTRAOP_THREADS': '2', 'TF_NUM_INTEROP_THREADS': '2', 'OMP_NUM_THREADS': '2',
        'OPENBLAS_NUM_THREADS': '1', 'TF_CPP_MIN_LOG_LEVEL': '2'}.items():
        os.environ[name] = value
    if args.command == 'prepare':
        args.sidecar = args.sidecar or args.output
        args.gains_desc = args.gains_desc or args.output / 'gains_DESC.npz'
        args.gains_num = args.gains_num or args.output / 'gains_NUM.npz'
        config = prepare(args)
        print(json.dumps({'prepared': True, 'config_sha256': digest(Path(config['output']) / 'frozen_config.json')}))
        return
    config = read_json(args.output / 'frozen_config.json')
    verify_contract(config)
    if args.command == 'train':
        if args.condition is None or args.seed is None:
            parser.error('train requires one explicit --condition and --seed')
        locks = args.output / '.locks'
        locks.mkdir(parents=True, exist_ok=True)
        with (locks / (args.condition + '_seed' + str(args.seed) + '.lock')).open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError('This condition/seed is already running') from error
            train_one(config, args.condition, args.seed, args.release)
    else:
        records = [validate_run(path.parent, config) for path in sorted((args.output / 'runs').glob('*/complete.json'))]
        print(json.dumps({'verified_completed_runs': len(records), 'frozen_contract_intact': True}))


if __name__ == '__main__':
    main()
