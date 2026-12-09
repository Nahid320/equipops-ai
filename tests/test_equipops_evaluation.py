"""Step 9 integration and regression checks; no network or API key required."""
from __future__ import annotations

from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import equipops_evaluation as ev
import equipops_database as db
import equipops_analytics as analytics


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def benchmark(self, rows):
        target = self.root / 'cases.jsonl'
        target.write_text('\n'.join(json.dumps(r) for r in rows)+'\n', encoding='utf-8')
        return target

    def retrieval_case(self, **changes):
        row = {'id': 'r1', 'type': 'retrieval', 'question': 'hydraulic hose',
               'expected_references': ['DOC-ABC#page:1']}
        row.update(changes)
        return row

    def test_load_cases_fingerprint_and_bom(self):
        target = self.root / 'cases.jsonl'
        target.write_text('\ufeff'+json.dumps(self.retrieval_case()), encoding='utf-8')
        cases, checksum = ev.load_cases(target)
        self.assertEqual(cases[0]['id'], 'r1')
        self.assertEqual(len(checksum), 64)

    def test_reject_duplicate_ids_and_invalid_json(self):
        with self.assertRaises(ev.EvaluationError):
            ev.load_cases(self.benchmark([self.retrieval_case(), self.retrieval_case()]))
        path = self.root/'invalid.jsonl'
        path.write_text('{whoops', encoding='utf-8')
        with self.assertRaises(ev.EvaluationError):
            ev.load_cases(path)

    def test_reject_unlabeled_retrieval_and_unbounded_rag(self):
        for row in [self.retrieval_case(expected_references=[]),
                    {'id': 'r', 'type': 'rag', 'question': 'hello'},
                    {'id': 'r', 'type': 'rag', 'question': 'hello', 'expected_abstain': 'false'},
                    self.retrieval_case(extra='not allowed')]:
            with self.subTest(row=row), self.assertRaises(ev.EvaluationError):
                ev.load_cases(self.benchmark([row]))

    def test_retrieval_metrics_exact_positions(self):
        hits = [{'reference': 'noise'}, {'reference': 'R1'}, {'reference': 'R2'}]
        result = ev.retrieval_metrics(hits, ['R1', 'R2'], 3)
        self.assertEqual(result['hit_at_k'], 1.0)
        self.assertEqual(result['recall_at_k'], 1.0)
        self.assertEqual(result['mrr_at_k'], 0.5)
        self.assertTrue(0 < result['ndcg_at_k'] < 1)

    def test_retrieval_miss_and_duplicate_results(self):
        self.assertEqual(ev.retrieval_metrics([], ['R'], 3)['mrr_at_k'], 0)
        self.assertEqual(ev.retrieval_metrics([{'reference': 'R'}, {'reference': 'R'}], ['R'], 3)['recall_at_k'], 1)

    def test_retrieval_real_step3_step4_integration(self):
        generated = ev.build_demo(self.root/'demo')
        cases, digest = ev.load_cases(generated['benchmark'])
        result = ev.evaluate_cases(cases, store=generated['store'])
        self.assertEqual(result['passed'], 1, result)
        self.assertEqual(result['retrieval_means']['mrr_at_k'], 1)
        self.assertTrue(digest)
        self.assertTrue(Path(generated['manual']).exists())

    def test_retrieval_failure_is_counted_as_zero_not_dropped(self):
        cases = [self.retrieval_case(), self.retrieval_case(id='r2', question='fail')]
        def retrieve(question, **kwargs):
            if question == 'fail':
                raise RuntimeError('network failure')
            return [{'reference': 'DOC-ABC#page:1'}]
        result = ev.evaluate_cases(cases, retrieval=retrieve)
        self.assertEqual(result['passed'], 1)
        self.assertEqual(result['failed'], 1)
        self.assertEqual(result['retrieval_means']['hit_at_k'], 0.5)
        self.assertIn('network failure', result['cases'][1]['error'])

    def test_rag_requires_explicit_opt_in(self):
        cases = [{'id': 'g1', 'type': 'rag', 'question': 'question', 'expected_abstain': True}]
        with self.assertRaises(ev.EvaluationError):
            ev.evaluate_cases(cases)

    def test_rag_abstention_and_grounded_claim(self):
        rag_case = {'id': 'g1', 'type': 'rag', 'question': 'question', 'expected_abstain': False,
                    'expected_references': ['R1']}
        def answer(*args, **kwargs):
            return {'abstained': False, 'claims': [{'source_id': 'S1', 'reference': 'R1'}],
                    'sources': [{'id': 'S1', 'reference': 'R1'}], 'model_called': True}
        result = ev.evaluate_cases([rag_case], run_rag=True, rag=answer)
        self.assertEqual(result['passed'], 1)
        self.assertTrue(result['cases'][0]['citation_integrity'])

    def test_rag_rejects_mismatched_source_id_reference_pair(self):
        rag_case = {'id': 'g1', 'type': 'rag', 'question': 'question', 'expected_abstain': False}
        def answer(*args, **kwargs):
            return {'abstained': False, 'claims': [{'source_id': 'S1', 'reference': 'R2'}],
                    'sources': [{'id': 'S1', 'reference': 'R1'}, {'id': 'S2', 'reference': 'R2'}]}
        result = ev.evaluate_cases([rag_case], run_rag=True, rag=answer)
        self.assertEqual(result['failed'], 1)
        self.assertFalse(result['cases'][0]['citation_integrity'])

    def test_rag_abstention_passes_and_claimless_nonabstention_fails(self):
        rag_case = {'id': 'g1', 'type': 'rag', 'question': 'unknown', 'expected_abstain': True}
        def answer(*args, **kwargs):
            return {'abstained': True, 'claims': [], 'sources': []}
        self.assertEqual(ev.evaluate_cases([rag_case], run_rag=True, rag=answer)['passed'], 1)
        rag_case['expected_abstain'] = False
        self.assertEqual(ev.evaluate_cases([rag_case], run_rag=True, rag=answer)['failed'], 1)

    def test_business_real_database_report_matches_labeled_metrics(self):
        path = self.root/'fleet.sqlite3'
        db.initialize(path)
        db.add_asset(path, 'EX-01', 'Excavator', 'excavator', '150.00')
        db.reserve(path, 'EX-01', 'Example Construction', '2027-04-01', '2027-04-03')
        actual = analytics.report('2027-04-01', '2027-04-03', path)
        self.assertEqual(actual['booked_days'], 3)
        case = {'id': 'b1', 'type': 'business', 'start': '2027-04-01', 'end': '2027-04-03',
                'expected_metrics': {'booked_days': 3, 'asset_count': 1}}
        result = ev.evaluate_cases([case], database=path)
        self.assertEqual(result['passed'], 1, result)
        case['expected_metrics']['booked_days'] = 5
        result = ev.evaluate_cases([case], database=path)
        self.assertEqual(result['failed'], 1)
        self.assertEqual(result['cases'][0]['mismatches']['booked_days']['actual'], 3)

    def test_comparison_detects_regressions_and_mismatch(self):
        prior = {'benchmark_sha256': 'same', 'total': 4, 'passed': 4,
                 'settings': {'mode': 'lexical', 'k': 5, 'run_rag': False},
                 'retrieval_means': {'mrr_at_k': 0.9}}
        now = {**prior, 'passed': 3, 'retrieval_means': {'mrr_at_k': 0.8}}
        self.assertFalse(ev.compare_reports(now, prior)['passed'])
        self.assertTrue(ev.compare_reports(now, prior, max_pass_rate_drop=0.25, max_mrr_drop=0.11)['passed'])
        with self.assertRaises(ev.EvaluationError):
            ev.compare_reports({**now, 'benchmark_sha256': 'changed'}, prior)

    def test_atomic_report_save_and_load(self):
        path = self.root/'nested/report.json'
        ev.save_report(path, {'cases': [], 'passed': 1})
        self.assertEqual(json.loads(path.read_text())['passed'], 1)
        self.assertFalse(path.with_name('report.json.tmp').exists())

    def test_cli_demo_and_run_end_to_end_offline(self):
        demo = self.root/'demo'
        with redirect_stdout(StringIO()):
            self.assertEqual(ev.main(['demo', '--out', str(demo)]), 0)
        out = self.root/'report.json'
        with redirect_stdout(StringIO()):
            rc = ev.main(['run', str(demo/'benchmark.jsonl'), '--store', str(demo/'documents'),
                          '--mode', 'lexical', '--out', str(out)])
        self.assertEqual(rc, 0)
        report = json.loads(out.read_text(encoding='utf-8'))
        self.assertEqual(report['total'], 1)
        self.assertEqual(report['passed'], 1)
        with redirect_stdout(StringIO()):
            rc = ev.main(['run', str(demo/'benchmark.jsonl'), '--store', str(demo/'documents'),
                          '--baseline', str(out), '--out', str(self.root/'new.json')])
        self.assertEqual(rc, 0)

    def test_cli_fails_when_no_index(self):
        path = self.benchmark([self.retrieval_case()])
        with redirect_stdout(StringIO()):
            rc = ev.main(['run', str(path), '--store', str(self.root/'missing'),
                          '--out', str(self.root/'report.json')])
        self.assertEqual(rc, 1)


if __name__ == '__main__':
    unittest.main()
