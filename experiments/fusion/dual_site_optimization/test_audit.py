"""Focused failure tests for the fusion input gate; no patient data or fitting."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np


SPEC = importlib.util.spec_from_file_location("fusion_input_audit", Path(__file__).with_name("audit.py"))
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


class InputGateTests(unittest.TestCase):
    def test_duplicate_subject_is_rejected(self):
        with self.assertRaises(ValueError):
            AUDIT.unique_rows([{"subject": "one"}, {"subject": "one"}], "subject")

    def test_empty_subject_is_rejected(self):
        with self.assertRaises(ValueError):
            AUDIT.unique_rows([{"subject": ""}], "subject")

    def test_fold_without_anemia_is_rejected(self):
        labels = np.tile([0, 1], 5)
        folds = np.repeat(np.arange(1, 6), 2)
        labels[:2] = 0
        with self.assertRaises(ValueError):
            AUDIT.verify_fold_support(labels, folds)

    def test_supported_folds_preserve_all_patients(self):
        labels = np.tile([0, 0, 0, 1], 5)
        folds = np.repeat(np.arange(1, 6), 4)
        counts = AUDIT.verify_fold_support(labels, folds)
        self.assertEqual(sum(v["subjects"] for v in counts.values()), len(labels))
        self.assertTrue(all(v["training_anemia"] == 4 for v in counts.values()))

    def test_changed_source_stops_before_read(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source.txt"
            source.write_text("changed clinical authority")
            audit = AUDIT.Audit(root)
            with self.assertRaises(ValueError):
                audit.record(source, "0" * 64)
            self.assertTrue((root / "source_inventory_private.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
