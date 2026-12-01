"""Paths and artifact helpers for the separately authorized test extension."""
from pathlib import Path

from experiments.jev_router.development_study.common import (
    canonical, digest, file_binding, private_output, read_json, write_json, write_once,
)

WORKSPACE = Path('/home/ubuntu/Desktop/UROP_Depressive_Dectection')
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUTPUT = WORKSPACE / 'Data/runs/hique_jev_paper_test_20261011'
V1_OUTPUT = WORKSPACE / 'Data/runs/hique_jev_serialization_v1'
V2_OUTPUT = WORKSPACE / 'Data/runs/hique_jev_development_v2'
V10_OUTPUT = WORKSPACE / 'Data/runs/hique_v10_input_resolution_20261009/experiment'
SEEDS = (101, 211, 307, 401, 503)

__all__ = [
    'WORKSPACE', 'ROOT', 'HERE', 'OUTPUT', 'V1_OUTPUT', 'V2_OUTPUT', 'V10_OUTPUT',
    'SEEDS', 'canonical', 'digest', 'file_binding', 'private_output', 'read_json',
    'write_json', 'write_once',
]
