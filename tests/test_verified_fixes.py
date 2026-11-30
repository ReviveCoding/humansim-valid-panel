"""Synthetic regression checks; no archived analysis or survey inputs are loaded."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'tools' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MixtureOutputTests(unittest.TestCase):
    def setUp(self):
        self.tool = load_tool('replay_mixtures')
        self.temp = tempfile.TemporaryDirectory(prefix='g8-regression-')
        self.addCleanup(self.temp.cleanup)
        self.destination = Path(self.temp.name) / 'mixtures.json'
        self.work = Path(self.temp.name) / 'absent-work'

    def invoke(self):
        self.tool.main([str(self.work), str(self.destination)])

    def test_existing_destination_is_rejected_before_analysis(self):
        original = b'previous evidence\x00\xff'
        self.destination.write_bytes(original)
        with patch.object(self.tool, 'analyze') as analysis:
            with self.assertRaises(FileExistsError):
                self.invoke()
        analysis.assert_not_called()
        self.assertEqual(self.destination.read_bytes(), original)

    def test_new_destination_preserves_json_and_stdout(self):
        payload = {'stats': {'brier': 0.125}, 'final_outcomes_scored': 0}
        stdout = io.StringIO()
        with patch.object(self.tool, 'analyze', return_value=payload) as analysis:
            with contextlib.redirect_stdout(stdout):
                self.invoke()
        analysis.assert_called_once_with(self.work.resolve())
        self.assertEqual(self.destination.read_text(), json.dumps(payload, indent=2) + '\n')
        self.assertEqual(stdout.getvalue(), json.dumps(payload) + '\n')

    def test_intervening_creation_is_rejected(self):
        def analysis(work):
            self.destination.write_bytes(b'intervening evidence')
            return {'final_outcomes_scored': 0}

        with patch.object(self.tool, 'analyze', side_effect=analysis):
            with self.assertRaises(FileExistsError):
                self.invoke()
        self.assertEqual(self.destination.read_bytes(), b'intervening evidence')

    def test_dangling_symlink_is_rejected_before_analysis(self):
        target = self.destination.with_name('absent-target')
        self.destination.symlink_to(target)
        with patch.object(self.tool, 'analyze') as analysis:
            with self.assertRaises(FileExistsError):
                self.invoke()
        analysis.assert_not_called()
        self.assertTrue(self.destination.is_symlink())
        self.assertFalse(target.exists())


class ValidationMessageTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.enter_context = stack.enter_context
        self.tool = load_tool('check')
        self.root = Path('/synthetic-g8')
        self.work = self.root / 'work'
        self.receipt = {'checked': dict.fromkeys(self.tool.ALL_STAGES, 'historical'),
                        'stage': 'all', 'baseline': 'public', 'final_outcomes_scored': 0}
        lock = {'hashes': {str(i): 'synthetic-digest' for i in range(19)},
                'calibration': {'contact': {'first14_end_exclusive': 30}}}
        documents = {
            self.work / 'verification.json': self.receipt,
            self.work / 'independent_scores.json': {
                'score_rows_verified': 157, 'fields_per_row': 10, 'final_outcome_rows_read': 0},
            self.work / 'run/aggregate/lock.json': lock,
        }
        tables = {self.work / 'run/aggregate' / name: b'synthetic table\n'
                  for name in self.tool.TABLES}
        self.enter_context(patch.object(self.tool, 'read', side_effect=documents.__getitem__))
        self.enter_context(patch.object(Path, 'read_bytes', autospec=True, side_effect=tables.__getitem__))
        archive = self.enter_context(patch.object(self.tool, 'ZipFile')).return_value.__enter__.return_value
        archive.read.side_effect = lambda name: (json.dumps(lock).encode() if name == 'aggregate/lock.json'
                                                 else tables[self.work / 'run' / name])
        self.enter_context(patch.object(self.tool, 'validate_inputs'))
        self.enter_context(patch.object(self.tool, 'selected', side_effect=lambda root: self.tool.validate_work(root, self.work)))

    def output(self, *args):
        stdout = io.StringIO()
        with patch('sys.argv', ['check.py', str(self.root), *args]), contextlib.redirect_stdout(stdout):
            self.tool.main()
        return stdout.getvalue()

    def assert_scope(self, output):
        self.assertIn('PASS current receipts, 19-entry probability lock and five score/comparison tables.', output)
        self.assertIn('Historical receipts report', output)
        self.assertIn('157-row score audit', output)
        self.assertIn('Current probability arrays were not rehashed; scores were not recomputed.', output)
        self.assertNotIn('PASS 19 probability blocks', output)

    def test_status_describes_current_checks_and_historical_audits(self):
        self.assert_scope(self.output())

    def test_full_validation_describes_current_checks_and_historical_audits(self):
        output = self.output('--validate-full', str(self.work))
        self.assert_scope(output)
        self.assertIn('Historical receipt reports public E1-E5 completion.', output)

    def test_path_output_stays_machine_readable(self):
        self.assertEqual(self.output('--e5-path'), str(self.work) + '\n')

    def test_matching_receipts_without_arrays_still_pass(self):
        self.assertEqual(self.tool.validate_work(self.root, self.work, full=True), self.work)

    def test_changed_table_is_still_rejected(self):
        with patch.object(Path, 'read_bytes', return_value=b'changed table'):
            with self.assertRaisesRegex(ValueError, 'scores.csv differs'):
                self.tool.validate_work(self.root, self.work)


class ReferenceProjectionTests(unittest.TestCase):
    def test_frozen_encoder_label_and_source_identity(self):
        import hashlib
        from zipfile import ZipFile
        path = ROOT / "release/G8_HumanSim/public_baseline.py"
        spec = importlib.util.spec_from_file_location("public_baseline", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        reference = b'    "provenance": "Synthetic projection"}'
        with tempfile.TemporaryDirectory() as directory:
            kit = Path(directory) / "reference.zip"
            with ZipFile(kit, "w") as archive:
                archive.writestr("G8_HumanSim/public_baseline.py", reference)
            with patch.object(module, "REFERENCE_ENCODER_SHA256", hashlib.sha256(reference).hexdigest()):
                self.assertEqual(module.reference_provenance(kit), "Synthetic projection")
            with self.assertRaisesRegex(ValueError, "reference projection encoder differs"):
                module.reference_provenance(kit)


if __name__ == '__main__':
    unittest.main()
