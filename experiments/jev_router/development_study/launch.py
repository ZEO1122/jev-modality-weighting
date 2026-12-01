"""Committed ORX stage dispatch for the user-approved v2 study."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

WORKSPACE = Path('/home/ubuntu/Desktop/UROP_Depressive_Dectection')
SNAPSHOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUTPUT = WORKSPACE / 'Data/runs/hique_jev_development_v2'
HIQUE = '/home/ubuntu/anaconda3/envs/hique/bin/python'
CAPTION = str(WORKSPACE / '.tmp/jev_caption_env/bin/python')


def main():
    if SNAPSHOT == WORKSPACE:
        raise RuntimeError('Study compute requires a committed ORX snapshot')
    selection = json.loads((HERE / 'launch_selection.json').read_text())
    authorization = json.loads((HERE / 'execution_authorization.json').read_text())
    if authorization.get('status') != 'user_authorized' or authorization.get('study_id') != 'hique_jev_four_lane_v2':
        raise RuntimeError('Execution authorization missing')
    for name in ('Data', '.tmp', '.env'):
        target = SNAPSHOT / name
        if not target.exists():
            target.symlink_to(WORKSPACE / name, target_is_directory=name != '.env')
        if target.resolve() != (WORKSPACE / name).resolve():
            raise ValueError('Unexpected private runtime mount')
    env = os.environ.copy()
    env.update({'PYTHONPATH': str(SNAPSHOT), 'PYTHONDONTWRITEBYTECODE': '1',
                'TF_NUM_INTRAOP_THREADS': '2', 'TF_NUM_INTEROP_THREADS': '2',
                'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1',
                'TF_CPP_MIN_LOG_LEVEL': '2', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                'TOKENIZERS_PARALLELISM': 'false'})
    prefix = 'experiments.jev_router.development_study.'

    def run(module, args, python=HIQUE):
        child_env = env.copy()
        if module in ('experiment', 'evaluate', 'baseline_parity'):
            child_env['CUDA_VISIBLE_DEVICES'] = '-1'
        subprocess.run([python, '-m', prefix + module, *args], cwd=SNAPSHOT, env=child_env, check=True)

    stage = selection['stage']
    print(json.dumps({'event': 'v2_stage_start', 'stage': stage, 'selection': selection}), flush=True)
    if stage == 'foundation':
        run('evidence', ['render-e0', '--output', str(OUTPUT)])
        run('descriptors', ['--output', str(OUTPUT), '--profiles', 'E0'])
    elif stage == 'evidence':
        run('evidence', ['extract', '--output', str(OUTPUT), '--workers', str(selection.get('workers', 2))])
        run('evidence', ['render', '--output', str(OUTPUT)])
    elif stage == 'render':
        run('evidence', ['render', '--output', str(OUTPUT)])
    elif stage == 'descriptors':
        run('descriptors', ['--output', str(OUTPUT), '--profiles', selection['profiles'], '--device', 'cuda'])
    elif stage == 'baseline_parity':
        run('baseline_parity', ['--output', str(OUTPUT)])
    elif stage == 'judgments':
        args = ['--output', str(OUTPUT), '--sets', selection['sets'], '--live']
        if selection.get('pilot'):
            args.append('--pilot')
        run('cache', args)
    elif stage == 'train_condition':
        condition = selection['condition']
        run('experiment', ['prepare', '--output', str(OUTPUT), '--condition', condition])
        run('experiment', ['release', '--output', str(OUTPUT), '--condition', condition])
        for seed in (101, 211, 307, 401, 503):
            run('experiment', ['train', '--output', str(OUTPUT), '--condition', condition,
                '--seed', str(seed), '--release', str(OUTPUT / 'conditions' / condition / 'release.json')])
    elif stage in ('caption_probe', 'caption_corpus'):
        action = 'probe' if stage == 'caption_probe' else 'corpus'
        run('caption_runner', [action, '--runtime', selection['runtime'], '--output', str(OUTPUT)], python=CAPTION)
    elif stage == 'evaluate':
        args = ['summarize', '--output', str(OUTPUT)]
        if selection.get('allow_partial'):
            args.append('--allow-partial')
        run('evaluate', args)
    elif stage == 'diagnose':
        for seed in (101, 211, 307, 401, 503):
            args = ['diagnose', '--output', str(OUTPUT), '--condition', selection['condition'], '--seed', str(seed)]
            if selection.get('layer_readouts'):
                args.append('--layer-readouts')
            run('evaluate', args)
    elif stage == 'report':
        run('report', ['--output', str(OUTPUT)], python='/home/ubuntu/anaconda3/bin/python')
    else:
        raise ValueError('Unregistered committed stage')


if __name__ == '__main__':
    main()
