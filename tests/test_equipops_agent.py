"""Step 10: agent security, tool routing, real SQLite integration, and mocked Responses."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import equipops_agent as agent
from equipops_database import initialize, load_database_state


class FakeResponses:
    def __init__(self, *items):
        self.items = list(items)
        self.requests = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if not self.items:
            raise AssertionError('Unexpected model request')
        return self.items.pop(0)


def call(name, arguments, call_id='call1'):
    return SimpleNamespace(output=[{'type': 'function_call', 'name': name,
                                    'call_id': call_id, 'arguments': json.dumps(arguments)}],
                           output_text='', status='completed', usage=SimpleNamespace(input_tokens=21, output_tokens=7))


def final(text='Answer based on live SQL data'):
    return SimpleNamespace(output=[{'type': 'message', 'role': 'assistant',
                                    'content': [{'type': 'output_text', 'text': text}]}],
                           output_text=text, status='completed', usage=SimpleNamespace(input_tokens=9, output_tokens=5))


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name) / 'fleet.sqlite3'
        initialize(self.db, demo=True)
        self.store = Path(self.tmp.name) / 'documents'

    def invoke(self, tool, args):
        return agent.run_tool(tool, args, db_path=self.db, store=self.store)

    def test_registry_covers_all_business_capabilities(self):
        self.assertEqual({t['name'] for t in agent.TOOLS}, {
            'fleet_summary', 'fleet_assets', 'check_availability', 'rental_quote',
            'rental_analytics', 'maintenance_due', 'maintenance_orders',
            'maintenance_report', 'manual_answer'})
        for spec in agent.TOOLS:
            self.assertTrue(spec['strict'])
            self.assertFalse(spec['parameters']['additionalProperties'])
            self.assertEqual(set(spec['parameters']['required']), set(spec['parameters']['properties']))

    def test_fleet_summary_real_sql(self):
        output = self.invoke('fleet_summary', {})
        self.assertEqual(output['asset_count'], 3)
        self.assertEqual(output['currency'], 'CAD')

    def test_fleet_assets_safe_projection_and_filter(self):
        output = self.invoke('fleet_assets', {'asset_id': 'EX-101', 'category': None})
        self.assertEqual(output['count'], 1)
        self.assertEqual(output['assets'][0]['id'], 'EX-101')
        self.assertNotIn('customer', json.dumps(output))
        self.assertEqual(self.invoke('fleet_assets', {'asset_id': 'INVALID', 'category': None})['count'], 0)

    def test_availability_checks_real_reservations(self):
        state = load_database_state(self.db)
        booking = next(b for b in state['bookings'].values() if b['asset_id'] == 'EX-101')
        output = self.invoke('check_availability', {'start': booking['start'], 'end': booking['end'], 'category': None})
        self.assertNotIn('EX-101', [a['id'] for a in output['assets']])

    def test_quote_refuses_conflict_and_does_not_book(self):
        state = load_database_state(self.db)
        booking = next(b for b in state['bookings'].values() if b['asset_id'] == 'EX-101')
        before = len(state['bookings'])
        quote = self.invoke('rental_quote', {'asset_id': 'EX-101', 'start': booking['start'], 'end': booking['end']})
        self.assertFalse(quote['available'])
        self.assertIsNone(quote['scheduled_quote'])
        self.assertFalse(quote['reservation_created'])
        self.assertEqual(len(load_database_state(self.db)['bookings']), before)

    def test_quote_free_slot_exact_money(self):
        quote = self.invoke('rental_quote', {'asset_id': 'WL-201', 'start': '2030-04-01', 'end': '2030-04-03'})
        self.assertEqual((quote['days'], quote['scheduled_quote']), (3, '975.00'))

    def test_analytics_real_sql_and_missing_actuals(self):
        data = self.invoke('rental_analytics', {'start': '2030-04-01', 'end': '2030-04-30', 'category': None})
        self.assertEqual(data['asset_count'], 3)
        self.assertIn('financials_completed_in_window', data)
        self.assertIn('definitions', data)

    def test_maintenance_reports_real_sql(self):
        due = self.invoke('maintenance_due', {'as_of': '2030-04-01'})
        self.assertEqual(due['plans'], 0)
        self.assertEqual(self.invoke('maintenance_orders', {'state': None})['total'], 0)
        output = self.invoke('maintenance_report', {'start': '2030-04-01', 'end': '2030-04-30'})
        self.assertEqual(output['fleet_assets'], 3)

    def test_manual_answer_delegates_to_citation_checked_rag(self):
        result = {'answer': 'Check hose wear [S1]', 'abstained': False,
                  'claims': [{'statement': 'Check hose wear', 'reference': 'Manual p.7',
                              'evidence_quote': 'Check hydraulic hose wear during inspection'}],
                  'sources': [{'id': 'S1', 'document_id': 'doc1', 'title': 'Manual',
                               'reference': 'Manual p.7', 'locator': {'page': 7}, 'asset_ids': []}],
                  'usage': None}
        with patch.object(agent, 'answer_question', return_value=result) as mocked:
            answer = self.invoke('manual_answer', {'question': 'How to inspect?', 'asset_id': None})
            self.assertEqual(answer['claims'][0]['reference'], 'Manual p.7')
            self.assertNotIn('text', answer['sources'][0])
            self.assertEqual(mocked.call_args.kwargs['store'], self.store)

    def test_invalid_tool_never_runs(self):
        for name in ('reserve', 'delete_all', '__import__', 'execute_sql'):
            with self.subTest(name=name), self.assertRaises(agent.AgentError):
                self.invoke(name, {})

    def test_rejects_invalid_arguments(self):
        cases = [
            ('fleet_summary', {'bad': 'x'}),
            ('fleet_assets', {'asset_id': None}),
            ('maintenance_orders', {'state': 'deleted'}),
            ('check_availability', {'start': '2030-01-02', 'end': '2030-01-01', 'category': None}),
            ('maintenance_due', {'as_of': '2030-20-01'}),
            ('manual_answer', {'question': '', 'asset_id': None}),
        ]
        for name, args in cases:
            with self.subTest(name=name, args=args), self.assertRaises(agent.AgentError):
                self.invoke(name, args)

    def test_agent_multi_tool_loop_and_usage(self):
        resp = FakeResponses(call('fleet_summary', {}),
                             call('rental_quote', {'asset_id': 'WL-201', 'start': '2030-04-01', 'end': '2030-04-03'}, 'c2'),
                             final('Three machines; WL-201 quote is CAD 975.00'))
        result = agent.ask('What equipment and rental price?', db_path=self.db, client=SimpleNamespace(responses=resp))
        self.assertEqual(result['model_requests'], 3)
        self.assertEqual([i['name'] for i in result['tool_calls']], ['fleet_summary', 'rental_quote'])
        self.assertEqual(result['usage'], {'input_tokens': 51, 'output_tokens': 19})
        self.assertFalse(result['tool_calls'][1]['result']['reservation_created'])
        self.assertFalse(resp.requests[0]['store'])
        self.assertFalse(resp.requests[0]['parallel_tool_calls'])
        self.assertIn('function_call_output', [e['type'] for e in resp.requests[1]['input'] if 'type' in e])

    def test_agent_citations_preserved(self):
        rag = {'answer': 'Inspect hoses [S1]', 'abstained': False,
               'claims': [{'statement': 'Inspect hoses', 'reference': 'p.3', 'evidence_quote': 'Inspect hoses daily.'}],
               'sources': [], 'usage': None}
        resp = FakeResponses(call('manual_answer', {'question': 'Hoses?', 'asset_id': None}), final('Inspect hoses.'))
        with patch.object(agent, 'answer_question', return_value=rag):
            result = agent.ask('Hoses?', db_path=self.db, client=SimpleNamespace(responses=resp))
        self.assertEqual(result['citations'][0]['reference'], 'p.3')

    def test_budget_enforced(self):
        resp = FakeResponses(call('fleet_summary', {}), call('fleet_summary', {}, 'another'))
        with self.assertRaisesRegex(agent.AgentError, 'budget'):
            agent.ask('summary', db_path=self.db, client=SimpleNamespace(responses=resp), max_tool_calls=1)
        self.assertEqual(resp.requests[1]['tool_choice'], 'none')

    def test_parallel_calls_rejected(self):
        response = call('fleet_summary', {})
        response.output.append({'type': 'function_call', 'name': 'fleet_summary', 'call_id': 'two', 'arguments': '{}'})
        with self.assertRaisesRegex(agent.AgentError, 'Parallel'):
            agent.ask('summary', db_path=self.db, client=SimpleNamespace(responses=FakeResponses(response)))

    def test_repeated_call_id_rejected(self):
        resp = FakeResponses(call('fleet_summary', {}), call('fleet_summary', {}))
        with self.assertRaisesRegex(agent.AgentError, 'duplicated'):
            agent.ask('summary', db_path=self.db, client=SimpleNamespace(responses=resp))

    def test_invalid_json_rejected(self):
        response = call('fleet_summary', {})
        response.output[0]['arguments'] = '{'
        with self.assertRaisesRegex(agent.AgentError, 'JSON'):
            agent.ask('summary', db_path=self.db, client=SimpleNamespace(responses=FakeResponses(response)))

    def test_missing_db_fails_before_model_call(self):
        with self.assertRaises(Exception):
            agent.ask('summary', db_path=self.db.parent / 'missing.sqlite3',
                      client=SimpleNamespace(responses=FakeResponses()))

    def test_cli_offline_mock(self):
        resp = FakeResponses(call('fleet_summary', {}), final('Three assets'))
        with patch('builtins.print') as printed:
            rc = agent.main(['Fleet summary', '--db', str(self.db)], client=SimpleNamespace(responses=resp))
        self.assertEqual(rc, 0)
        self.assertEqual(json.loads(printed.call_args.args[0])['answer'], 'Three assets')

    def test_client_loads_dotenv_before_sdk(self):
        import types
        events = []
        dotenv = types.ModuleType('dotenv')
        dotenv.load_dotenv = lambda **kw: events.append(('dotenv', kw['dotenv_path']))
        sdk = types.ModuleType('openai')
        sdk.OpenAI = lambda **kwargs: events.append(('openai', kwargs['api_key'])) or object()
        with patch.dict(sys.modules, {'dotenv': dotenv, 'openai': sdk}), patch.dict('os.environ', {'OPENAI_API_KEY': 'test-key'}):
            agent._client()
        self.assertEqual(events[0], ('dotenv', agent.PROJECT_ROOT / '.env'))
        self.assertEqual(events[1], ('openai', 'test-key'))

    def test_tool_error_surfaces_without_fake_answer_data(self):
        resp = FakeResponses(call('rental_quote', {'asset_id': 'BOGUS', 'start': '2030-01-01', 'end': '2030-01-03'}), final('Unknown asset'))
        data = agent.ask('Quote unknown', db_path=self.db, client=SimpleNamespace(responses=resp))
        self.assertTrue(data['tool_calls'][0]['result']['tool_failed'])
        self.assertNotIn('scheduled_quote', data['tool_calls'][0]['result'])


if __name__ == '__main__':
    unittest.main()
