"""Small development-contract fixtures. No survey files, model fits or final labels."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
import check

try:
    import numpy as np
    import e6_primary as e6
except ModuleNotFoundError as exc:
    if exc.name not in {'numpy', 'pandas', 'scipy'}:
        raise
    e6 = None


@unittest.skipIf(e6 is None, 'requires the pinned scientific runtime')
class IssueContractTests(unittest.TestCase):
    def test_person_fold_and_issue_day_cutoffs(self):
        folds = np.array([0, 0, 1, 1, 2, 2])
        days = np.array([1, 9, 2, 3, 4, 99])
        codes = np.array([2, 1, 1, 2, 1, -9])
        cut = e6.training_cutoffs(folds, days, codes)
        self.assertEqual(cut[0], 4)
        target = dict(day=np.array([10, 10, 10, 10, -1]), fold=np.zeros(5, int))
        timing = e6.issuance_timing(target, np.array([3, 10, 11, -1, 2]), cut, [11, 10, 8])
        self.assertEqual(timing['date_order_verified'].tolist(), [True, False, False, False, False])
        self.assertEqual(timing['calibration_label_cutoff'].tolist(), [8, 8, 8, 8, -1])
        self.assertEqual(timing['training_label_cutoff'].tolist(), [4]*5)
        days[2] = -1
        self.assertEqual(e6.training_cutoffs(folds, days, codes)[0], -1)

    def test_score_flow_is_exhaustive_and_keeps_empty_period(self):
        day = np.array([1, 2, 3, -1, 3, 3])
        groups = e6.assessment_groups(day, 7)
        y = np.array([1, 0, np.nan, 0, 1, 5])
        w = np.array([1, 3, 1, 2, np.inf, 0])
        p = np.array([.8, .2, .9, .2, .8, .5])
        rows = {r['period']: r for r in e6.point_rows(y, w, p, groups, 'A')}
        total = rows['all']
        self.assertEqual((total['n_issued'], total['n_scored'], total['n_invalid_outcome'],
                          total['n_invalid_weight']), (6, 3, 2, 1))
        self.assertAlmostEqual(total['brier'], .04)
        self.assertEqual(total['n'], total['n_scored'])
        for key in ('n_issued', 'n_scored', 'n_invalid_outcome', 'n_invalid_weight'):
            self.assertEqual(total[key], sum(rows[p][key] for p in ('early','late','unknown_date')))
        self.assertIsNone(rows['late']['brier'])

    def test_failed_and_constant_balancing_are_distinct(self):
        weights = np.ones(2)
        target = dict(fold=np.array([0]), day=np.array([4]), B=np.array([.25]))
        source = dict(endday=np.array([2,3]), w=weights, y=np.array([0,1]), B=np.full((1,2), .25))
        methods = SimpleNamespace(eligible=lambda s: np.ones(2,bool), neff=lambda w: 2.,
                                  one_offset=lambda p,y,w: 0.)
        x = np.array([[0.],[1.]])
        with patch.object(e6, 'least_squares', return_value=SimpleNamespace(success=False)):
            pred, diag = e6.issue(source,target,target['B'],np.array([1,2]),x,[x],methods)
        np.testing.assert_array_equal(pred,target['B'])
        self.assertEqual(diag[0]['balance_status'], 'solver_failed')
        self.assertFalse(diag[0]['used_roster'])
        _, diag = e6.issue(source,target,target['B'],np.array([1,2]),x,[x*0],methods)
        self.assertEqual(diag[0]['balance_status'], 'no_varying_features')

    def test_pilot_locks_dates_and_forecasts_before_scoring(self):
        import pandas as pd
        ids = np.arange(1, 1932)
        y = np.zeros(len(ids))
        y[:201], y[-1] = 1., np.nan
        # Fixed artificial forecasts satisfy the release comparator assertion.
        error = np.sqrt(.08163326991509177)
        base = np.where(y == 1, 1-error, error)
        day = np.full(len(ids), 10)
        day[-2:] = [20, -1]
        pre = np.ones(len(ids), int)
        pre[:3] = [10, 11, -1]
        target = dict(ids=ids, B=base, day=day, fold=np.zeros(len(ids), int))
        frame = pd.DataFrame(dict(V240001=ids, V243052=pre, V241458x=45)).set_index('V240001', drop=False)
        roster = frame.loc[frame.V243052 >= 0]
        mode = pd.Series(1, index=[*ids, 3000])
        source = dict(person=np.arange(5), codes=np.full(5, 2))
        panel = pd.DataFrame(dict(V160001_orig=source['person'], V203080=0))
        assets = SimpleNamespace(df=frame, panel=SimpleNamespace(frame=panel),
                                 old=SimpleNamespace(features=lambda frame, year: frame[['V241458x']]),
                                 bank=SimpleNamespace(close=lambda: None))
        pc = dict(id=np.array([3000]), age=np.array([2]), endday=np.array([9]),
                  w=np.ones(1), y=np.zeros(1), A=np.array([[.2]]), B=np.array([[.2]]))
        models = SimpleNamespace(folds=lambda people, salt: people,
                                 forward_predictions=lambda *args: ({'A':base[pre >= 0]}, None))
        helpers = SimpleNamespace(collect=lambda a:(source, None, None), day_numbers=np.asarray)
        freeze = SimpleNamespace(ep=SimpleNamespace(run=helpers, models=models),
                                 age_band=lambda s:np.full(len(s), 2),
                                 eligible=lambda stream:np.ones(1, bool), neff=lambda w:1.,
                                 one_offset=lambda b,y,w:0.)
        lock = {'calibration': {'contact': {'first14_end_exclusive': 15}},
                'hashes': {'contact_common':'fixture'}}
        adm = pd.DataFrame({'V240103b':np.ones(len(ids))}, index=ids)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            def observed(path, selected, item, final):
                self.assertEqual(set(selected) & final, set())
                receipt = json.loads((out/'issue-lock.json').read_text())
                self.assertEqual(receipt['ledger_sha256'], e6.file_hash(out/'issued.npz'))
                self.assertEqual(receipt['first14_end_exclusive'], 15)
                with np.load(out/'issued.npz', allow_pickle=False) as issued:
                    np.testing.assert_array_equal(issued['ids'], ids)
                    np.testing.assert_array_equal(issued['forecast_time'], day)
                    np.testing.assert_array_equal(issued['history_available_until'], pre)
                    self.assertFalse(issued['date_order_verified'][:3].any())
                    self.assertEqual(issued['calibration_label_cutoff'][-1], -1)
                    np.testing.assert_allclose(issued['balanced'], base, atol=1e-15, rtol=0)
                return y
            inputs = (freeze,SimpleNamespace(observed=observed),assets,None,adm,{4000},
                      {'E4':base},pc,target,roster,mode,lock)
            args = SimpleNamespace(interface_only=False, check_profiles=False, out=out)
            with patch.object(e6,'load_inputs',return_value=inputs):
                e6.run_pilot(args,out,{'fixture':True})
            summary = json.loads((out/'summary.json').read_text())
            self.assertEqual((summary['n_issued'],summary['n_scored']), (1931,1930))
            self.assertEqual(summary['n_date_order_unverified'], 4)
            self.assertAlmostEqual(summary['delta_brier'], 0.)


class InputContractTests(unittest.TestCase):
    def test_changed_period_with_identical_arrays_is_rejected(self):
        expected = {'hashes': {str(i):str(i) for i in range(19)},
                    'calibration': {'contact': {'first14_end_exclusive': 30}}}
        actual = json.loads(json.dumps(expected))
        check.validate_probability_lock(actual, expected)
        actual['calibration']['contact']['first14_end_exclusive'] += 1
        with self.assertRaisesRegex(ValueError, 'period'):
            check.validate_probability_lock(actual, expected)

    def test_consumer_uses_private_scratch_and_rejects_changed_source(self):
        from analysis_workspace import analysis_workspace, release_runner
        reproduce = release_runner()
        if not hasattr(check.hashlib, 'file_digest') or not reproduce.ARCHIVE.is_file():
            self.skipTest('release fixture requires the pinned runtime and local evidence ZIP')
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder) / 'work'
            work.mkdir()
            # Only tiny published code, manifests and aggregate controls.
            ref = reproduce.reference(work)
            ref.rename(work / 'run')
            run = work / 'run'
            (run/'private').mkdir()
            (run/'upstream/g8_analysis_inputs').mkdir()
            old = run/'upstream/g8_diagnostics/private/inputs/original/result/evidence/question_dictionary.json'
            old.parent.mkdir(parents=True)
            old.write_text('existing')
            before = old.stat().st_mtime_ns
            stale = SimpleNamespace(__file__=str(run/'method/study_io.py'))
            with patch.dict(sys.modules, {'study_io':stale}):
                with analysis_workspace(work) as (scratch, provenance):
                    self.assertNotEqual(scratch, run)
                    self.assertIn('method/study_io.py', provenance['module_sha256'])
                    self.assertIsNone(sys.modules.get('study_io'))
                    rebuilt = scratch/old.relative_to(run)
                    rebuilt.parent.mkdir(parents=True, exist_ok=True)
                    rebuilt.write_text('new scratch dictionary')
                self.assertIs(sys.modules['study_io'], stale)
            self.assertFalse(scratch.exists())
            self.assertEqual((old.read_text(), old.stat().st_mtime_ns), ('existing', before))
            table = run/'aggregate/joint_contrasts.csv'
            saved = table.read_bytes()
            table.write_bytes(b'changed reference')
            with self.assertRaisesRegex(ValueError, 'joint_contrasts'):
                with analysis_workspace(work):
                    self.fail('changed reference comparison reached consumer')
            table.write_bytes(saved)
            source = run/'method/study_io.py'
            source.write_bytes(source.read_bytes()+b'\n')
            with self.assertRaisesRegex(ValueError, 'study_io.py'):
                with analysis_workspace(work):
                    self.fail('changed code reached consumer')
