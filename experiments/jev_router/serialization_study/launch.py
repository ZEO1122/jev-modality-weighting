"""Fixed ORX snapshot entry; stage selection is committed, never an env knob."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

WORKSPACE = Path('/home/ubuntu/Desktop/UROP_Depressive_Dectection')
SNAPSHOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUTPUT = WORKSPACE / 'Data/runs/hique_jev_serialization_v1'
PYTHON = Path('/home/ubuntu/anaconda3/envs/hique/bin/python')


def main():
    if SNAPSHOT == WORKSPACE:
        raise RuntimeError('Full experiment stages require an immutable ORX snapshot')
    selection = json.loads((HERE / 'launch_selection.json').read_text())
    for name in ('Data', '.tmp', '.env'):
        target = SNAPSHOT / name
        if not target.exists():
            target.symlink_to(WORKSPACE / name, target_is_directory=name != '.env')
        if target.resolve() != (WORKSPACE / name).resolve():
            raise ValueError('Unexpected private mount')
    environment = os.environ.copy()
    environment.update({'PYTHONPATH': str(SNAPSHOT), 'PYTHONDONTWRITEBYTECODE': '1',
        'TF_NUM_INTRAOP_THREADS': '2', 'TF_NUM_INTEROP_THREADS': '2',
        'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1', 'TF_CPP_MIN_LOG_LEVEL': '2',
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'})
    module_prefix = 'experiments.jev_router.serialization_study.'
    stage = selection['stage']
    print(json.dumps({'event': 'jev_study_stage', 'stage': stage, 'snapshot': str(SNAPSHOT)}), flush=True)
    if stage == 'pilot':
        command = [str(PYTHON), '-m', module_prefix + 'cache_scores', '--output', str(OUTPUT),
                   '--provider', 'typesafe', '--variant', 'DESC', '--pilot', '--live']
    elif stage == 'corpus':
        pilot = json.loads((OUTPUT / 'pilot_typesafe_DESC.json').read_text())
        if pilot['schema_success_rate'] < .95 or not pilot['gain_intervention_present']:
            raise RuntimeError('Pilot did not release corpus calls')
        command = [str(PYTHON), '-m', module_prefix + 'cache_scores', '--output', str(OUTPUT),
                   '--provider', 'typesafe', '--variant', selection['variant'], '--live']
    elif stage == 'embed':
        command = [str(PYTHON), '-m', module_prefix + 'sidecar', 'embed', '--output', str(OUTPUT), '--device', 'cpu']
    elif stage == 'prepare':
        subprocess.run([str(PYTHON), '-m', module_prefix + 'experiment', 'prepare',
            '--output', str(OUTPUT), '--sidecar', str(OUTPUT),
            '--gains-desc', str(OUTPUT / 'gains_DESC.npz'), '--gains-num', str(OUTPUT / 'gains_NUM.npz'),
            '--protocol', str(HERE / 'protocol.json')], cwd=SNAPSHOT, env=environment, check=True)
        command = [str(PYTHON), '-m', module_prefix + 'verify_preflight', '--output', str(OUTPUT)]
    elif stage == 'train_condition':
        for seed in (101, 211, 307, 401, 503):
            subprocess.run([str(PYTHON), '-m', module_prefix + 'experiment', 'train',
                '--output', str(OUTPUT), '--condition', selection['condition'], '--seed', str(seed),
                '--release', str(OUTPUT / 'verification/release.json')],
                cwd=SNAPSHOT, env=environment, check=True)
        return
    elif stage == 'train':
        command = [str(PYTHON), '-m', module_prefix + 'experiment', 'train', '--output', str(OUTPUT),
                   '--condition', selection['condition'], '--seed', str(selection['seed']),
                   '--release', str(OUTPUT / 'verification/release.json')]
    elif stage == 'summarize':
        command = [str(PYTHON), '-m', module_prefix + 'evaluate', 'summarize', '--output', str(OUTPUT)]
    elif stage == 'diagnose':
        for seed in (101, 211, 307, 401, 503):
            subprocess.run([str(PYTHON), '-m', module_prefix + 'evaluate', 'diagnose',
                '--output', str(OUTPUT), '--condition', 'RJ_DESC', '--seed', str(seed)],
                cwd=SNAPSHOT, env=environment, check=True)
        return
    else:
        raise ValueError('Unknown committed experiment stage')
    result = subprocess.run(command, cwd=SNAPSHOT, env=environment, check=False)
    sys.exit(result.returncode)


if __name__ == '__main__':
    main()
