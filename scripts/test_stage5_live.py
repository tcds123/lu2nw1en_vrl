"""Tests for the Stage 5 live small-batch runner (offline mock transport; no network)."""
import json
import os
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, '/data/zhuldz/skillopt')
import stage5_run as R  # noqa: E402
import stage5_live as L  # noqa: E402


class LiveManifestTest(unittest.TestCase):
    def test_validation_caps(self):
        m = {'mode': 'live-glm-smallbatch', 'paid_authorized': True, 'model': 'glm-5.2',
             'route': L.BASE_URL, 'max_attempts': 32, 'max_reserved_tokens': 2_000_000,
             'output_cap_tokens': 205_704, 'wall_seconds': 1800}
        self.assertIs(L.validate_live_manifest(m), m)
        for bad in ({'max_attempts': 33}, {'max_reserved_tokens': 2_000_001},
                    {'output_cap_tokens': 205_705}, {'wall_seconds': 1801},
                    {'paid_authorized': False}, {'mode': 'x'}):
            with self.assertRaises(L.LiveStop):
                L.validate_live_manifest({**m, **bad})

    def test_build_manifest_has_role_caps_and_caps(self):
        m = L.build_live_manifest(inputs_hashes={'a': 'b'}, legacy_sha256=['x', 'y'],
                                  round_qids_single=['1', '10'], a1_system={'d': 'e'})
        self.assertEqual(m['max_attempts'], 32)
        self.assertEqual(m['max_reserved_tokens'], 2_000_000)
        self.assertEqual(m['output_cap_tokens'], 205_704)
        self.assertEqual(m['role_caps']['parent'], 16384)
        self.assertEqual(m['role_caps']['rewrite'], 4096)
        self.assertEqual(m['role_caps']['distill'], 1500)

    def test_no_secret_in_manifest(self):
        m = L.build_live_manifest(inputs_hashes={'a': 'b'}, legacy_sha256=['x', 'y'],
                                  round_qids_single=['1', '10'], a1_system={'d': 'e'})
        self.assertNotIn('api_key', json.dumps(m).lower())

    def test_credentials_never_logged(self):
        # load_credentials must not print to stdout/stderr
        import io, contextlib
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                creds = L.load_credentials()
                key = creds['api_key']
                self.assertTrue(len(key) > 0)
                self.assertNotIn(key, out.getvalue() + err.getvalue())
            except L.LiveConfigError:
                pass


class LiveBatchDryRunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import stage5_appsplus_prod as P
        cls.prod = P.load_frozen_inputs()
        cls.P = P

    def _transport(self):
        def mock(key, payload):
            role = payload['role']
            if role in ('parent', 'train'):
                c = '```python\nprint(0)\n```'
            elif role == 'rewrite':
                c = '# New skill v1\n'
            elif role == 'distill':
                c = json.dumps([])
            elif role == 'merge':
                c = json.dumps([])
            elif role == 'compose':
                body = json.loads(payload['body']['messages'][1]['content'])
                c = json.dumps({'parent_sha256': body['parent_sha256'], 'operations': []})
            else:
                c = 'x'
            return {'content': c, 'model': 'glm-5.2', 'finish_reason': 'stop',
                    'usage': {'prompt_tokens': 10, 'completion_tokens': 5}, 'reasoning_content': None}
        return mock

    def test_22_call_sequence_and_caps(self):
        import stage5_live_run as LR
        with TemporaryDirectory() as d:
            hashes = LR.build_inputs(os.path.join(d, 'intake'), self.prod)
            m = L.build_live_manifest(inputs_hashes=hashes,
                                      legacy_sha256=[R.hashed(p.read_bytes()) for p in (R.LEGACY, R.TEMPLATES)],
                                      round_qids_single=['1', '10'],
                                      a1_system={'distill': self.P.A1_DISTILL_SYSTEM,
                                                 'merge': self.P.A1_MERGE_SYSTEM,
                                                 'compose': self.P.A1_COMPOSE_SYSTEM})
            recs, summ = LR.run_batch(os.path.join(d, 'intake'), os.path.join(d, 'j.sqlite'), m, {},
                                      transport=self._transport())
        self.assertEqual(len(recs), 22)
        self.assertEqual(sum(1 for r in recs if r['role'] == 'parent'), 2)
        self.assertEqual(sum(1 for r in recs if r['role'] == 'rewrite'), 8)
        self.assertEqual(sum(1 for r in recs if r['role'] == 'train'), 8)
        self.assertEqual(sum(1 for r in recs if r['role'] == 'distill'), 2)
        self.assertEqual(sum(1 for r in recs if r['role'] == 'merge'), 1)
        self.assertEqual(sum(1 for r in recs if r['role'] == 'compose'), 1)
        self.assertEqual(summ['output_cap_used'], 205704)
        self.assertEqual(summ['thinking_nonempty'], 0)
        self.assertEqual(summ['models'], ['glm-5.2'])

    def test_stop_on_thinking_nonempty(self):
        import stage5_live_run as LR
        tr = self._transport()
        def bad(key, payload):
            r = tr(key, payload)
            r['reasoning_content'] = 'thinking...'
            return r
        with TemporaryDirectory() as d:
            hashes = LR.build_inputs(os.path.join(d, 'intake'), self.prod)
            m = L.build_live_manifest(inputs_hashes=hashes,
                                      legacy_sha256=[R.hashed(p.read_bytes()) for p in (R.LEGACY, R.TEMPLATES)],
                                      round_qids_single=['1', '10'],
                                      a1_system={'distill': self.P.A1_DISTILL_SYSTEM,
                                                 'merge': self.P.A1_MERGE_SYSTEM,
                                                 'compose': self.P.A1_COMPOSE_SYSTEM})
            with self.assertRaises(LR.BatchStop):
                LR.run_batch(os.path.join(d, 'intake'), os.path.join(d, 'j.sqlite'), m, {}, transport=bad)

    def test_stop_on_model_mismatch(self):
        import stage5_live_run as LR
        tr = self._transport()
        def bad(key, payload):
            r = tr(key, payload); r['model'] = 'glm-9'; return r
        with TemporaryDirectory() as d:
            hashes = LR.build_inputs(os.path.join(d, 'intake'), self.prod)
            m = L.build_live_manifest(inputs_hashes=hashes,
                                      legacy_sha256=[R.hashed(p.read_bytes()) for p in (R.LEGACY, R.TEMPLATES)],
                                      round_qids_single=['1', '10'],
                                      a1_system={'distill': self.P.A1_DISTILL_SYSTEM,
                                                 'merge': self.P.A1_MERGE_SYSTEM,
                                                 'compose': self.P.A1_COMPOSE_SYSTEM})
            with self.assertRaises(LR.BatchStop):
                LR.run_batch(os.path.join(d, 'intake'), os.path.join(d, 'j.sqlite'), m, {}, transport=bad)


if __name__ == '__main__':
    unittest.main()
