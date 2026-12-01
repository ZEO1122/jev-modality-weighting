"""Prepare the previously declared test cohort without fitting or model selection.

All outputs are new private artifacts. Existing V10 inputs, training references,
and checkpoints are read-only; feature computation must run in an ORX snapshot.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from experiments.hique.v10_input_resolution_study import experiment as v10
from experiments.jev_router.test_evaluation.common import (
    OUTPUT, ROOT, V10_OUTPUT, WORKSPACE, canonical, digest, private_output,
    read_json, write_once,
)

DATA = WORKSPACE / 'Data/DAIC-WOZ'
MAPPING_OUTPUT = V10_OUTPUT.parent
HISTORICAL_PROTOCOL = WORKSPACE / 'Data/runs/hique_v9_test_20261009/protocol.json'
BASELINE = ROOT / 'experiments/hique/paper_baseline_2026-10-10.json'
MODEL = WORKSPACE / '.tmp/hique_weights/roberta-base'
EXPECTED_COUNT, EXPECTED_POSITIVE, EXPECTED_SLOTS = 46, 14, 1798


def read_roster(path, id_column, label_column=None):
    """Read declared columns strictly; PHQ8 aliases must not hide schema errors."""
    result = {}
    with Path(path).open(newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError('Empty roster')
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        required = {id_column} | ({label_column} if label_column else set())
        if not required.issubset(reader.fieldnames):
            raise ValueError('Roster columns differ from the declared schema')
        for row in reader:
            if not row.get(id_column, '').strip():
                continue
            pid = int(row[id_column])
            if pid in result:
                raise ValueError('Duplicate participant in roster')
            label = int(row[label_column]) if label_column else None
            if label_column and label not in (0, 1):
                raise ValueError('Test labels must be binary')
            result[pid] = label
    return result


def frozen_union(expected_hash):
    """Load only the audited pure interval helper; never execute notebook cells."""
    notebook = read_json(v10.V9_NOTEBOOK)
    cells = [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']
    if hashlib.sha256(json.dumps(cells, ensure_ascii=False).encode()).hexdigest() != v10.V9_CODE_SHA256:
        raise ValueError('The frozen V9 notebook changed')
    nodes = [node for source in cells for node in ast.parse(source).body
             if isinstance(node, ast.FunctionDef) and node.name == 'union']
    if len(nodes) != 1:
        raise ValueError('Missing or duplicate frozen interval helper')
    # Python 3.12 added empty type_params to FunctionDef dumps; the original
    # definition hash was recorded under Python 3.9. Whole-code bytes are also
    # pinned above, so normalize only this absent-in-3.9 AST field.
    for node in ast.walk(nodes[0]):
        if hasattr(node, 'type_params') and node.type_params == []:
            node._fields = tuple(name for name in node._fields if name != 'type_params')
    try:
        tree_dump = ast.dump(nodes[0], include_attributes=False, show_empty=True)
    except TypeError:  # Python <3.13 always included empty lists.
        tree_dump = ast.dump(nodes[0], include_attributes=False)
    if hashlib.sha256(tree_dump.encode()).hexdigest() != expected_hash:
        raise ValueError('The frozen interval helper changed')
    namespace = {'math': math}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(v10.V9_NOTEBOOK), 'exec'), namespace)
    return namespace['union']


def make_last_rows(events, participant_ids, union):
    """Selection depends on frozen question events, never outcome labels."""
    by_id = {int(row['participant_id']): row for row in events}
    if len(by_id) != len(events) or len(set(participant_ids)) != len(participant_ids):
        raise ValueError('Duplicate participant records')
    result = []
    for pid in participant_ids:
        record = by_id[pid]
        if record['split'] != 'test':
            raise ValueError('A non-test participant reached test preparation')
        excluded = {row['row_id'] for row in record.get('source_rows', [])
                    if row.get('classification', '').startswith('excluded_intro')}
        slots = []
        for selection in v10.select_events(record, 'LAST'):
            for event in selection['events']:
                if event['question_row_id'] in excluded or excluded.intersection(event.get('answer_row_ids', [])):
                    raise ValueError('Excluded introduction survived into a selected QA')
            slots.append(v10.merge_slot(selection, selection['events'], {'union': union}))
        if not slots:
            raise ValueError('Declared test participant has no usable QA')
        result.append(v10.selected_row(record, slots))
    return result


def write_records_once(path, records):
    path = Path(path)
    content = ''.join(canonical(record) + '\n' for record in records).encode()
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError('Refusing to change previously frozen test segments')
    else:
        with path.open('xb') as stream:
            os.chmod(path, 0o600)
            stream.write(content)
    return hashlib.sha256(content).hexdigest()


def source_key(path):
    """Keep source bindings stable across equivalent committed ORX snapshots."""
    path = Path(path).resolve()
    try:
        return 'source:' + path.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def prepare_cohort_and_plans(output=OUTPUT):
    output = private_output(output)
    baseline = read_json(BASELINE)
    for relative, expected in baseline['frozen_baseline_artifact_sha256'].items():
        if digest(WORKSPACE / relative) != expected:
            raise ValueError('An original baseline artifact changed')
    config = read_json(V10_OUTPUT / 'frozen_config.json')
    original_v10 = next(value for path, value in config['source_hashes'].items()
                       if Path(path).name == 'experiment.py')
    if digest(v10.__file__) != original_v10:
        raise ValueError('The reused V10 implementation changed')
    mapping = read_json(MAPPING_OUTPUT / 'application_summary.json')
    events_path = MAPPING_OUTPUT / 'events_M10.jsonl'
    policy_path = MAPPING_OUTPUT / 'mapping_policy.json'
    if (mapping.get('labels_accessed') is not False
            or digest(events_path) != mapping['output_hashes']['events_M10.jsonl']
            or digest(policy_path) != mapping['policy_sha256']):
        raise ValueError('Frozen label-independent mapping binding changed')

    official_path = DATA / 'test_split_Depression_AVEC2017.csv'
    labels_path = DATA / 'full_test_split.csv'
    official = read_roster(official_path, 'participant_ID')
    historical = read_json(HISTORICAL_PROTOCOL)
    ids = sorted(map(int, historical['participants']))
    excluded = {int(pid): reason for pid, reason in historical['exclusions'].items()}
    if (len(official) != 47 or len(ids) != EXPECTED_COUNT or len(excluded) != 1
            or set(ids) & set(excluded) or set(ids) | set(excluded) != set(official)):
        raise ValueError('The previously declared 46-person test cohort changed')
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    by_id = {int(row['participant_id']): row for row in events}
    if any(by_id[pid]['split'] != 'test' or by_id[pid]['events'] for pid in excluded):
        raise ValueError('Historical missing-interviewer exclusion no longer matches frozen events')
    rows = make_last_rows(events, ids, frozen_union(config['definition_hashes']['union']))
    selected_count = sum(len(row['slots']) for row in rows)
    if selected_count != EXPECTED_SLOTS:
        raise ValueError('Frozen LAST selected test QA count differs')

    # Outcomes are joined only after the roster and all QA choices are fixed.
    labels = read_roster(labels_path, 'Participant_ID', 'PHQ_Binary')
    if set(labels) != set(official):
        raise ValueError('Official roster and supplied label roster differ')
    ordered_labels = [labels[pid] for pid in ids]
    if sum(ordered_labels) != EXPECTED_POSITIVE:
        raise ValueError('The recorded test label distribution differs')
    sources = [official_path, labels_path, HISTORICAL_PROTOCOL, BASELINE,
               V10_OUTPUT / 'frozen_config.json', events_path, policy_path,
               MAPPING_OUTPUT / 'application_summary.json', Path(v10.__file__), v10.V9_NOTEBOOK,
               Path(__file__)]
    source_hashes = {source_key(path): digest(path) for path in sources}
    segment_hash = write_records_once(output / 'segments_LAST.jsonl', rows)
    cohort = {
        'schema_version': 1, 'split': 'test', 'participant_ids': ids, 'labels': ordered_labels,
        'source_split_count': len(official), 'participant_count': len(ids),
        'positive_count': sum(ordered_labels), 'negative_count': len(ids) - sum(ordered_labels),
        'selected_qa_count': selected_count,
        'exclusions': {str(pid): reason for pid, reason in excluded.items()},
        'exclusion_policy': 'Pre-existing missing-interviewer-transcript exclusion only; no new test exclusions.',
        'label_source': str(labels_path), 'label_column': 'PHQ_Binary',
        'source_hashes': source_hashes, 'segments_sha256': segment_hash,
        'labels_for_evaluation_only': True, 'labels_used_for_qa_selection': False,
        'test_informs_model_choice': False, 'prior_test_exposure': True,
        'mapping_audit_included_test_transcripts': True, 'training_or_tuning': False,
        'repeat_policy': 'LAST', 'position_policy': 'R',
        'v9_definition_hashes': config['definition_hashes'],
        'frozen_baseline_artifact_sha256': baseline['frozen_baseline_artifact_sha256'],
    }
    write_once(output / 'cohort.json', cohort)
    return cohort


def extract_features(output=OUTPUT, device='cuda'):
    if device not in ('cpu', 'cuda'):
        raise ValueError('Feature device must be explicitly cpu or cuda')
    output = private_output(output)
    cohort = prepare_cohort_and_plans(output)
    completed_path = output / 'feature_manifest.json'
    if completed_path.exists():
        completed = read_json(completed_path)
        if (completed.get('status') != 'complete' or completed.get('device') != device
                or completed['cohort_sha256'] != digest(output / 'cohort.json')
                or any(digest(path) != expected for path, expected in completed['artifact_hashes'].items())):
            raise ValueError('Completed test feature artifacts changed')
        return completed
    rows = [json.loads(line) for line in (output / 'segments_LAST.jsonl').read_text().splitlines()]
    source_config = read_json(V10_OUTPUT / 'frozen_config.json')
    ns, definitions = v10.load_v9(output)
    if definitions != cohort['v9_definition_hashes']:
        raise ValueError('Audited extraction definitions changed')
    versions = ns['library_versions']()
    if versions != source_config['runtime_versions']:
        raise ValueError('Use the original HiQuE extraction environment')
    model_files = read_json(V10_OUTPUT / 'features/text_cache.json')['identity']['model_files']
    if any(digest(MODEL / name) != expected for name, expected in model_files.items()):
        raise ValueError('Frozen RoBERTa weights or tokenizer changed')
    extraction = {'LAST': rows}
    ns['extract_audio_visual'](extraction, output, DATA)
    ns['extract_hypothesis_text'](extraction, output, MODEL, device)
    v10.assemble({'test_LAST': rows}, extraction, output, ns)
    feature_path = output / 'features/test_LAST.npz'
    with np.load(feature_path, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    ns['feature_validate_arrays'](arrays)
    if (arrays['participant_ids'].tolist() != cohort['participant_ids']
            or set(arrays['split'].tolist()) != {'test'}
            or int(arrays['question_presence'].sum()) != EXPECTED_SLOTS):
        raise ValueError('Prepared features differ from frozen test cohort or slots')
    text_meta = read_json(output / 'features/text_cache.json')
    if text_meta['identity']['model_files'] != model_files:
        raise ValueError('Test text extraction did not use the original model files')
    binding = {
        'status': 'complete', 'participant_count': len(rows), 'selected_qa_count': EXPECTED_SLOTS,
        'features_path': str(feature_path), 'features_sha256': digest(feature_path),
        'cohort_sha256': digest(output / 'cohort.json'),
        'segments_sha256': digest(output / 'segments_LAST.jsonl'),
        'definition_hashes': definitions, 'runtime_versions': versions,
        'model_files': model_files, 'device': device, 'training_or_tuning': False,
        'raw_features': True, 'fitted_test_transformations': False,
        'artifact_hashes': {str(path): digest(path) for path in sorted((output / 'features').rglob('*'))
                            if path.is_file()},
    }
    write_once(output / 'feature_manifest.json', binding)
    return binding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('cohort', 'features'))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    result = (prepare_cohort_and_plans(args.output) if args.stage == 'cohort'
              else extract_features(args.output, args.device))
    print(canonical({key: result[key] for key in ('participant_count', 'selected_qa_count')}))


if __name__ == '__main__':
    main()
