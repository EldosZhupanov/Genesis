"""Stdlib-only saved-cache audit regression checks; never import ML packages."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('jit004_audit', ROOT / 'tools/audit_foundation_fp32_jit004.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class CacheAuditTests(unittest.TestCase):
    def test_manifest_detects_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'binary').write_bytes(b'original')
            manifest = {'binary': audit.sha(root / 'binary')}
            self.assertEqual(audit.verify(manifest, root), 1)
            (root / 'binary').write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError, 'Hash mismatch'):
                audit.verify(manifest, root)

    def test_manifest_refuses_escape(self):
        with self.assertRaisesRegex(ValueError, 'Unsafe manifest'):
            audit.verify({'../other': 'invalid'})

    def test_absolute_children_reject_old_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            refs = {}
            for i in range(7):
                p = root / str(i)
                p.write_bytes(b'binary')
                refs[str(i)] = str(p)
            audit.child_refs(root, refs)
            refs['0'] = '/a_previous_cache/0'
            with self.assertRaisesRegex(ValueError, 'Stale/foreign'):
                audit.child_refs(root, refs)

    def test_resource_decomposition_and_unknowns(self):
        d = audit.read(audit.OLD / 'run001/metadata.json')
        self.assertEqual(d['config']['budget_s'], 300)
        ev = audit.events(audit.OLD / 'run001/events.jsonl')
        old = audit.events(ROOT / 'results/foundation_kernel_003/A002/run001/events.jsonl')
        r = audit.resource_estimate([e for e in ev if e['stage'] == 'compiler_return'],
                                    [e for e in old if e['stage'] == 'compiler_end'])
        self.assertAlmostEqual(r['completed003_total_s'], 254.939714875, places=6)
        self.assertEqual(r['fit_within_300'], 'NOT_JUSTIFIED')
        self.assertIsNone(r['unvisited_upper_count'])
        self.assertEqual(r['memory']['estimated_bytes'], sum(r['memory'][k] for k in
                         ('payload', 'workspace_adjoints', 'autotuner_L2_flush', 'reserve')))
        for scenario in r['scenarios'].values():
            self.assertEqual(scenario['total_s'], sum(scenario['components_s'].values()))
        self.assertFalse(r['scenarios']['conservative_scenario_not_upper_bound']['arithmetic_fits_300'])
        self.assertLess(r['scenarios']['conservative_scenario_not_upper_bound']['total_s'], 600)

    def test_complete_saved_audit_fresh_process_without_ML(self):
        # Real entry point; audit() itself rejects ML imports and verifies all
        # cache/groups/old manifests. Subprocess avoids process-global test state.
        code = "import runpy,json; m=runpy.run_path('tools/audit_foundation_fp32_jit004.py'); d=m['audit'](); print(json.dumps({k:d[k] for k in ('complete_groups','new_groups','absolute_child_refs','GPU_executed')}))"
        done = subprocess.run([sys.executable, '-B', '-c', code], cwd=ROOT, text=True,
                              capture_output=True, timeout=60, check=True)
        d = json.loads(done.stdout)
        self.assertEqual(d, {'complete_groups': 67, 'new_groups': 11, 'absolute_child_refs': 469, 'GPU_executed': False})

    def test_no_overwriting_saved_outputs(self):
        done = subprocess.run([sys.executable, '-B', 'tools/audit_foundation_fp32_jit004.py',
                               '--output', 'results/foundation_fp32_jit_cache_audit_004/run001'],
                              cwd=ROOT, text=True, capture_output=True, timeout=10)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn('Never overwrite an audit result', done.stderr)


if __name__ == '__main__':
    unittest.main()
