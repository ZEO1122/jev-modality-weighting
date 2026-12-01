import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.jev_router.development_study import descriptors
from experiments.jev_router.development_study.common import digest


class DescriptorStateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / 'states').mkdir()
        self.ids = np.array([1, 2])
        self.splits = np.array(['train', 'dev'])
        self.eligible = np.zeros((2, 85), bool)
        self.eligible[:, 0] = True
        self.rows = [{'participant_id': int(pid), 'split': str(split), 'slot': 0,
                      'eligible': True, 'state': {'synthetic': True}, 'state_content_tokens': 5}
                     for pid, split in zip(self.ids, self.splits)]

    def tearDown(self):
        self.temp.cleanup()

    def save(self, rows):
        path = self.root / 'states/EA.jsonl'
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
        (self.root / 'states/EA.manifest.json').write_text(json.dumps(
            {'status': 'complete', 'profile': 'EA', 'records_sha256': digest(path)}))

    def load(self):
        return descriptors.load_states(self.root, 'EA', self.ids, self.splits, self.eligible)

    def test_exact_eligible_coverage(self):
        self.save(self.rows)
        rows, _ = self.load()
        self.assertEqual(rows, self.rows)

    def test_missing_duplicate_or_wrong_split_fail(self):
        wrong = copy.deepcopy(self.rows)
        wrong[1]['split'] = 'train'
        for rows in (self.rows[:1], self.rows + [self.rows[0]], wrong):
            self.save(rows)
            with self.assertRaises(ValueError):
                self.load()

    def test_payload_tampering_or_overflow_fails(self):
        self.save(self.rows)
        with (self.root / 'states/EA.jsonl').open('a') as stream:
            stream.write(' ')  # Even semantically harmless bytes break the frozen identity.
        with self.assertRaises(ValueError):
            self.load()
        rows = copy.deepcopy(self.rows)
        rows[0]['state_content_tokens'] = 4097
        self.save(rows)
        with self.assertRaises(ValueError):
            self.load()


if __name__ == '__main__':
    unittest.main()
