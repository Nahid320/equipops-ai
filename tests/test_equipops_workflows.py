"""Step 11 deterministic tests. Graph runtime integration needs installed LangGraph."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, mock
import tempfile
import unittest

import equipops_workflows as wf


class WorkflowTests(TestCase):
    def test_question_defaults(self):
        self.assertEqual(wf._validate(' check availability ', 'question', None, None, None, 6)['question'],
                         'check availability')

    def test_invalid_question(self):
        for value in ('', ' ', 'x' * 4001, 13):
            with self.subTest(value=str(value)[:9]), self.assertRaises(wf.WorkflowError):
                wf._validate(value, 'question', None, None, None, 6)

    def test_modes_reject_unknown(self):
        with self.assertRaises(wf.WorkflowError):
            wf._validate('test', 'write-bookings', None, None, None, 6)

    def test_tool_limit(self):
        for limit in (-1, 0, 9, True, 2.5):
            with self.subTest(limit=limit), self.assertRaises(wf.WorkflowError):
                wf._validate('test', 'question', None, None, None, limit)

    def test_fleet_review_dates_required(self):
        with self.assertRaisesRegex(wf.WorkflowError, 'requires'):
            wf._validate('Report', 'fleet-review', None, '2027-01-31', None, 6)

    def test_fleet_review_dates_validated(self):
        for start, end in [('2027-01-32', '2027-02-01'), ('2027/01/01', '2027-02-01'),
                           ('2027-04-01', '2027-01-01')]:
            with self.subTest(start=start, end=end), self.assertRaises(wf.WorkflowError):
                wf._validate('Report', 'fleet-review', start, end, None, 6)

    def test_fleet_review_asof_defaults_to_end(self):
        val = wf._validate('Report', 'fleet-review', '2027-01-01', '2027-01-31', None, 6)
        self.assertEqual(val['as_of'], '2027-01-31')

    def test_question_rejects_date_flags(self):
        with self.assertRaises(wf.WorkflowError):
            wf._validate('Report', 'question', '2027-01-01', None, None, 6)

    def test_plans(self):
        self.assertEqual(len(wf._plan({'mode': 'fleet-review'})['plan']), 4)
        self.assertEqual(len(wf._plan({'mode': 'question'})['plan']), 1)

    def test_approval_branches(self):
        self.assertEqual(wf._after_approval({'approved': False, 'mode': 'question'}), 'finish')
        self.assertEqual(wf._after_approval({'approved': True, 'mode': 'question'}), 'execute')
        self.assertEqual(wf._after_approval({'approved': True, 'mode': 'fleet-review'}), 'gather')
        self.assertEqual(wf._after_approval({'approved': 'true', 'mode': 'question'}), 'finish')

    def test_rejected_result_never_runs_agent(self):
        result = wf._finish({'mode': 'question', 'plan': ['ask'], 'events': ['rejected']})
        self.assertEqual(result['final']['tool_count'], 0)
        self.assertEqual(result['final']['status'], 'rejected')

    def test_fleet_review_gathers_actual_integrated_services(self):
        state = {'db_path': 'fleet.db', 'start': '2027-04-01', 'end': '2027-04-30',
                 'as_of': '2027-04-30', 'events': []}
        with mock.patch.object(wf, 'run_tool', side_effect=lambda name, args, **kwargs: {'name': name}) as call:
            output = wf._gather(state)
        self.assertEqual(set(output['observations']),
                         {'fleet_summary', 'rental_analytics', 'maintenance_due'})
        self.assertEqual(call.call_count, 3)
        self.assertEqual(call.call_args_list[1].args[1]['start'], '2027-04-01')

    def test_question_executes_step10_agent_without_reimplementing(self):
        state = {'mode': 'question', 'question': 'How many machines?', 'db_path': 'fleet.db',
                 'store': 'docs', 'max_tools': 4, 'events': []}
        with mock.patch.object(wf, 'ask', return_value={'answer': '3'}) as asked:
            result = wf._execute(state, client='fake')
        self.assertEqual(result['agent_result']['answer'], '3')
        self.assertEqual(asked.call_args.args[0], 'How many machines?')
        self.assertEqual(asked.call_args.kwargs['max_tool_calls'], 4)

    def test_fleet_review_executes_with_observations(self):
        state = {'mode': 'fleet-review', 'question': 'Summarize', 'db_path': 'fleet.db',
                 'store': 'docs', 'max_tools': 6, 'events': [],
                 'observations': {'fleet_summary': {'count': 3}}}
        with mock.patch.object(wf, 'ask', return_value={'answer': '3'}) as asked:
            wf._execute(state)
        self.assertIn('fleet_summary', asked.call_args.args[0])

    def test_verified_agent_result(self):
        call = {'name': 'fleet_summary', 'arguments': {}, 'result': {'total': 1}}
        checked = wf._verify_agent_result({'read_only': True, 'answer': 'One asset.',
                                            'tool_calls': [call], 'citations': [], 'usage': None})
        self.assertEqual(checked['tool_count'], 1)
        self.assertIn('not fact-checked', checked['notice'])

    def test_dangerous_tool_refused_in_verification(self):
        result = {'read_only': True, 'answer': 'done', 'tool_calls': [
            {'name': 'book_asset', 'arguments': {}, 'result': {'ok': True}}], 'citations': []}
        self.assertEqual(wf._verify({'agent_result': result, 'events': []})['final']['status'], 'failed')

    def test_unbacked_citation_rejected(self):
        result = {'read_only': True, 'answer': 'hello', 'tool_calls': [],
                  'citations': [{'statement': 'Inspect', 'reference': 'fake', 'evidence_quote': 'xyz'}]}
        with self.assertRaisesRegex(wf.WorkflowError, 'Citation'):
            wf._verify_agent_result(result)

    def test_matching_manual_citation_accepted(self):
        from equipops_agent import _args
        args = {'question': 'inspect', 'asset_id': None}
        _args('manual_answer', args)
        result = {'read_only': True, 'answer': 'Inspect.', 'tool_calls': [
            {'name': 'manual_answer', 'arguments': args, 'result': {
                'claims': [{'reference': 'doc#page1', 'evidence_quote': 'Inspect the hoses.'}]}}],
                  'citations': [{'statement': 'Inspect.', 'reference': 'doc#page1',
                                 'evidence_quote': 'Inspect the hoses.'}]}
        self.assertEqual(len(wf._verify_agent_result(result)['citations']), 1)

    def test_requires_read_only_attestation(self):
        for bad in ({'answer': 'x', 'tool_calls': [], 'citations': []}, None, {}):
            with self.subTest(bad=bad), self.assertRaises(wf.WorkflowError):
                wf._verify_agent_result(bad)

    def test_verify_and_complete(self):
        state = {'agent_result': {'read_only': True, 'answer': 'Answer',
                 'tool_calls': [], 'citations': []}, 'plan': ['ask'], 'events': []}
        self.assertEqual(wf._verify(state)['final']['status'], 'complete')

    def test_result_status_pending(self):
        class Graph:
            def get_state(self, config):
                return SimpleNamespace(values={'mode': 'question', 'plan': ['ask'], 'events': ['planned']},
                                       next=('approval',))
        self.assertTrue(wf._result(Graph(), {}, 't01')['approval_required'])

    def test_result_status_final(self):
        class Graph:
            def get_state(self, config):
                return SimpleNamespace(values={'final': {'status': 'complete', 'answer': 'yes'}}, next=())
        self.assertEqual(wf._result(Graph(), {}, 't01')['status'], 'complete')

    def test_explicit_boolean_approval_gate(self):
        fake_types = SimpleNamespace(interrupt=lambda payload: 'false')
        with mock.patch.dict('sys.modules', {'langgraph': mock.MagicMock(),
                                             'langgraph.types': fake_types}):
            with self.assertRaisesRegex(wf.WorkflowError, 'boolean'):
                wf._approval_node({'mode': 'question', 'plan': ['ask'], 'question': 'Q'})

    def test_workflow_invalid_invocation_rejected_before_graph(self):
        with self.assertRaises(wf.WorkflowError):
            wf.workflow(question='hello', decision=True)
        with self.assertRaises(wf.WorkflowError):
            wf.workflow()
        with self.assertRaises(wf.WorkflowError):
            wf.workflow(decision=True)
        with self.assertRaises(wf.WorkflowError):
            wf.workflow(question='hello', thread_id='../bad')

    def test_checkpoint_resume_protocol_mocked(self):
        class Graph:
            def __init__(self):
                self.next = ('approval',)
                self.values = {}
                self.inputs = []
            def get_state(self, config):
                return SimpleNamespace(values=self.values, next=self.next)
            def invoke(self, payload, config):
                self.inputs.append(payload)
                if isinstance(payload, dict):
                    self.values = {'mode': payload['mode'], 'plan': ['ask']}
                    self.next = ('approval',)
                else:
                    self.next = ()
                    self.values['final'] = {'status': 'rejected'}
        graph = Graph()
        graph.next = ()
        @contextmanager
        def checker(path):
            yield object()
        with mock.patch.object(wf, '_checkpoint_context', checker), \
             mock.patch.object(wf, 'build_graph', return_value=graph), \
             mock.patch.object(wf, 'load_database_state', return_value={}), \
             mock.patch.dict('sys.modules', {'langgraph': mock.MagicMock(),
                                             'langgraph.types': SimpleNamespace(Command=lambda resume: ('resume', resume))}):
            new = wf.workflow(question='Fleet?', thread_id='case123')
            self.assertEqual(new['status'], 'pending_approval')
            self.assertEqual(wf.workflow(thread_id='case123', decision=False)['status'], 'rejected')
            with self.assertRaisesRegex(wf.WorkflowError, 'No pending'):
                wf.workflow(thread_id='case123', decision=True)

    def test_sqlite_runtime_integration_when_installed(self):
        try:
            from langgraph.checkpoint.sqlite import SqliteSaver
            from langgraph.graph import StateGraph
        except ImportError:
            self.skipTest('LangGraph unavailable in this environment; run on user venv after install')
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_path = Path(tmp) / 'checkpoint.sqlite3'
            @contextmanager
            def checkpoint(path):
                with SqliteSaver.from_conn_string(str(path)) as saver:
                    yield saver
            with mock.patch.object(wf, 'load_database_state', return_value={}), \
                 mock.patch.object(wf, 'ask') as ask, \
                 mock.patch.object(wf, '_checkpoint_context', checkpoint):
                ask.return_value = {'read_only': True, 'answer': 'Two machines.',
                                    'tool_calls': [], 'citations': []}
                pending = wf.workflow(question='How many machines?', thread_id='test11',
                                      checkpoints=checkpoint_path)
                self.assertEqual(pending['status'], 'pending_approval')
                self.assertEqual(ask.call_count, 0)
                complete = wf.workflow(thread_id='test11', decision=True, checkpoints=checkpoint_path)
                self.assertEqual(complete['status'], 'complete')
                self.assertEqual(ask.call_count, 1)
                with self.assertRaises(wf.WorkflowError):
                    wf.workflow(thread_id='test11', decision=True, checkpoints=checkpoint_path)


if __name__ == '__main__':
    unittest.main()
