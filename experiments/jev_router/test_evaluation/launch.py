"""Fixed-command ORX dispatcher for the authorized frozen-checkpoint test study."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

from . import common

HIQUE = '/home/ubuntu/anaconda3/envs/hique/bin/python'


def main():
    root = common.ROOT.resolve()
    workspace = common.WORKSPACE.resolve()
    if root == workspace or workspace in root.parents:
        raise RuntimeError('Research compute requires an external committed ORX snapshot')
    selection = common.read_json(common.HERE / 'launch_selection.json')
    protocol = common.read_json(common.HERE / 'protocol.json')
    if protocol.get('status') != 'user_authorized' or protocol.get('study_id') != 'hique_jev_paper_test_20261011':
        raise RuntimeError('The separate test evaluation authorization is missing')
    for name in ('Data', '.tmp', '.env'):
        mount = root / name
        if not mount.exists():
            mount.symlink_to(workspace / name, target_is_directory=name != '.env')
        if mount.resolve() != (workspace / name).resolve():
            raise ValueError('Unexpected private runtime mount')
    env = os.environ.copy()
    env.update({'PYTHONPATH': str(root), 'PYTHONDONTWRITEBYTECODE': '1',
                'TF_NUM_INTRAOP_THREADS': '2', 'TF_NUM_INTEROP_THREADS': '2',
                'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1',
                'TF_CPP_MIN_LOG_LEVEL': '2', 'HF_HUB_OFFLINE': '1',
                'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'})

    def run(module, arguments):
        child_env = env.copy()
        if module == 'evaluate':
            child_env['CUDA_VISIBLE_DEVICES'] = '-1'
        subprocess.run([HIQUE, '-m', 'experiments.jev_router.test_evaluation.' + module,
                        *arguments], cwd=root, env=child_env, check=True)

    print(json.dumps({'event': 'paper_test_stage_start', 'selection': selection}), flush=True)
    stage = selection['stage']
    args = ['--output', str(common.OUTPUT)]
    if stage == 'prepare':
        run('prepare', ['cohort', *args])
        run('prepare', ['features', *args, '--device', 'cuda'])
    elif stage in ('basic', 'rich'):
        run('serialization', [stage, *args])
    elif stage == 'descriptors':
        run('descriptors', [*args, '--profiles', selection['profiles'], '--device', 'cuda'])
    elif stage == 'judgments':
        run('cache', [*args, '--sets', selection['sets'], '--live'])
    elif stage == 'dev-parity':
        run('evaluate', ['dev-parity', *args])
    elif stage == 'evaluate':
        for condition in selection.get('conditions', [None]):
            options = ['evaluate', *args, '--family', selection['family']]
            if condition is not None:
                options.extend(['--condition', condition])
            run('evaluate', options)
    elif stage == 'diagnose':
        run('evaluate', ['diagnose', *args, '--family', selection['family'],
                         '--condition', selection['condition']])
    elif stage == 'summarize':
        run('evaluate', ['summarize', *args])
    elif stage == 'report':
        run('report', args)
    else:
        raise ValueError('Unregistered committed test stage')


if __name__ == '__main__':
    main()
