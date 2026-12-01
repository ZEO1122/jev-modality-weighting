"""Small shared I/O helpers for the approved, private v2 execution artifacts."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / 'Data/runs/hique_jev_development_v2'
V1_OUTPUT = ROOT / 'Data/runs/hique_jev_serialization_v1'
HERE = Path(__file__).resolve().parent


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def private_output(path=OUTPUT):
    path = Path(path).resolve()
    permitted = (ROOT / 'Data/runs').resolve()
    if permitted not in path.parents:
        raise ValueError('Execution artifacts must remain under private Data/runs')
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path


def write_json(path, value):
    path = Path(path).resolve()
    private_output(path.parent)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    os.chmod(temporary, 0o600)
    temporary.replace(path)


def write_once(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise ValueError('Refusing to overwrite a different bound artifact')
        return
    write_json(path, value)


def file_binding(path):
    return {'path': str(Path(path).resolve()), 'sha256': digest(path)}
