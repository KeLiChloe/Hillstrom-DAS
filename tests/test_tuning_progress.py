import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import experiment_progress as progress
from scripts.finetune.finetune_dast import _TrackedFolds


class FoldProgressTests(unittest.TestCase):
    def test_worker_updates_are_separate_and_keep_fold_order(self):
        with TemporaryDirectory() as tmp, patch.object(progress, 'DIRECTORY', Path(tmp)):
            key = progress.report('Logistic action 调参', 'example.json', 'criteo',
                                  'conversion', 'linear', 0, 8, 'waiting',
                                  fold_run='batch', fold_count=2)
            def update(phase, inner):
                progress.report_fold(key, 'batch', 1, 2, 'C=0.1', phase, inner)
            def read(fold):
                return json.loads((Path(tmp) / 'folds' / f'{key}.{fold}.json').read_text())
            splits = [object(), object()]
            tracked = _TrackedFolds(splits, update)
            self.assertEqual(len(tracked), 2)
            progress.report_fold(key, 'batch', 2, 4, 'C=1', 'complete')
            for i, split in enumerate(tracked, 1):
                self.assertIs(split, splits[i-1])
                self.assertEqual(read(1)['inner'], i)
                self.assertEqual(read(1)['phase'], 'dams')
            self.assertEqual(read(1)['phase'], 'refit')
            self.assertEqual(read(2)['done'], 4)
            self.assertEqual(len(list(Path(tmp).glob('*.json'))), 1)
