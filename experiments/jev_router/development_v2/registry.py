"""Inspect the planned study matrix without launching compute or opening data."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def conditions():
    rows = []

    def add(name, stage, placement, profile, gate, judgment=None):
        rows.append({'id': name, 'stage': stage, 'placement': placement,
                     'profile': profile, 'gate': gate, 'judgment': judgment})

    for short, placement in [('QUERY', 'query_row'), ('FINAL', 'final_representation')]:
        for gate in ('uniform', 'global_mean', 'learned', 'jev'):
            add('P_' + short + '_' + gate.upper(), 1, placement, 'E0', gate,
                'Q0' if gate in ('jev', 'global_mean') else None)
    for profile in ('EA', 'EV', 'EAV'):
        for gate in ('learned', 'jev'):
            add('S_' + profile + '_' + gate.upper(), 2, 'final_representation',
                profile, gate, 'Q0' if gate == 'jev' else None)
    for gate in ('global_mean', 'slot_mean'):
        add('S_EAV_' + gate.upper(), 2, 'final_representation', 'EAV', gate, 'Q0')
    for judgment in ('Q1', 'Q2'):
        add('J_EAV_' + judgment, 3, 'final_representation', 'EAV', 'jev', judgment)
    for gate in ('global_mean', 'slot_mean'):
        add('J_EAV_Q2_' + gate.upper(), 3, 'final_representation', 'EAV', gate, 'Q2')
    for gate in ('learned', 'jev', 'global_mean', 'slot_mean'):
        name = 'C_LEARNED' if gate == 'learned' else 'C_' + gate.upper() + '_Q2'
        add(name, 4, 'final_representation', 'EAVC', gate,
            'Q2' if gate != 'learned' else None)
    return rows


def contrasts():
    return [
        {'id': 'full_pipeline_jev_vs_same_information_learning', 'primary': True,
         'terms': {'C_JEV_Q2': 1, 'C_LEARNED': -1}},
        {'id': 'placement_effect_on_jev_advantage', 'primary': False,
         'terms': {'P_FINAL_JEV': 1, 'P_FINAL_LEARNED': -1,
                   'P_QUERY_JEV': -1, 'P_QUERY_LEARNED': 1}},
        {'id': 'audio_evidence', 'primary': False,
         'terms': {'S_EA_JEV': 1, 'P_FINAL_JEV': -1}},
        {'id': 'visual_evidence', 'primary': False,
         'terms': {'S_EV_JEV': 1, 'P_FINAL_JEV': -1}},
        {'id': 'joint_evidence', 'primary': False,
         'terms': {'S_EAV_JEV': 1, 'P_FINAL_JEV': -1}},
        {'id': 'rich_evidence_jev_vs_learning', 'primary': False,
         'terms': {'S_EAV_JEV': 1, 'S_EAV_LEARNED': -1}},
        {'id': 'judgment_target', 'primary': False,
         'terms': {'J_EAV_Q1': 1, 'S_EAV_JEV': -1}},
        {'id': 'comparative_decision_protocol', 'primary': False,
         'terms': {'J_EAV_Q2': 1, 'J_EAV_Q1': -1}},
        {'id': 'caption_evidence', 'primary': False,
         'terms': {'C_JEV_Q2': 1, 'J_EAV_Q2': -1}},
        {'id': 'caption_specific_jev_advantage', 'primary': False,
         'terms': {'C_JEV_Q2': 1, 'C_LEARNED': -1,
                   'J_EAV_Q2': -1, 'S_EAV_LEARNED': 1}},
        {'id': 'final_dynamic_vs_global', 'primary': False,
         'terms': {'C_JEV_Q2': 1, 'C_GLOBAL_MEAN_Q2': -1}},
        {'id': 'final_dynamic_vs_slot', 'primary': False,
         'terms': {'C_JEV_Q2': 1, 'C_SLOT_MEAN_Q2': -1}},
    ]


def validate(protocol, root=ROOT):
    if protocol['status'] != 'preparation_only' or protocol['launch_enabled'] is not False:
        raise ValueError('This registry is preparation-only and cannot release execution')
    if protocol['training']['seeds'] != [101, 211, 307, 401, 503]:
        raise ValueError('The paired seed set changed')
    if (protocol['fixed_later_stage_placement'] != 'final_representation'
            or protocol['adaptive_dev_winner_selection'] is not False):
        raise ValueError('Later stages must not select a placement using dev outcomes')
    if protocol['cohort']['test_evaluation'] is not False:
        raise ValueError('The study does not authorize new test evaluation')
    for relative, expected in protocol['protected_sources'].items():
        path = Path(root) / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Protected source changed: ' + relative)
    rows = conditions()
    ids = {row['id'] for row in rows}
    if len(ids) != len(rows):
        raise ValueError('Duplicate study condition')
    for comparison in contrasts():
        if not set(comparison['terms']).issubset(ids) or sum(comparison['terms'].values()) != 0:
            raise ValueError('Invalid contrast: ' + comparison['id'])
    primary = [c for c in contrasts() if c['primary']]
    if len(primary) != 1 or primary[0]['terms'] != {'C_JEV_Q2': 1, 'C_LEARNED': -1}:
        raise ValueError('The single primary comparison changed')
    combinations = sorted({(row['profile'], row['judgment']) for row in rows
                           if row['judgment'] is not None})
    if len(combinations) != protocol['provider']['expected_unique_request_sets']:
        raise ValueError('Request-set count differs from the frozen proposal')
    requests = len(combinations) * protocol['cohort']['legacy_eligible_qa']
    if requests != protocol['provider']['expected_logical_requests']:
        raise ValueError('Logical request budget differs from the proposed matrix')
    return {'status': 'preparation_contract_valid', 'launch_enabled': False,
            'conditions': rows, 'contrasts': contrasts(),
            'fits_by_stage': {str(stage): sum(r['stage'] == stage for r in rows) * 5
                              for stage in (1, 2, 3, 4)},
            'total_planned_fits': len(rows) * 5,
            'unique_judgment_inputs': [list(item) for item in combinations],
            'planned_logical_requests': requests,
            'all_profiles_pilot_qa_requests_included_in_total': len(combinations) * 50,
            'unimplemented_components': [name for name, value in protocol['implementation_status'].items()
                                         if value == 'not_implemented'],
            'protected_source_count': len(protocol['protected_sources']),
            'patient_data_read': False, 'network_calls': 0, 'training_runs': 0}


def main():
    protocol = json.loads((HERE / 'protocol.json').read_text())
    print(json.dumps(validate(protocol), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
