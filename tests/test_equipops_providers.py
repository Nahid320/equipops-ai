"""Step 13: real SQL tool interface, both wire protocols, safe .env config."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import equipops_providers as p
from equipops_database import initialize, load_database_state


class FakeClaude:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.messages = self

    def create(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


def cl_tool(name='fleet_summary', args=None, id='toolu_1'):
    return NS(stop_reason='tool_use', content=[{'type': 'tool_use', 'id': id, 'name': name,
                                                 'input': {} if args is None else args}],
              usage=NS(input_tokens=30, output_tokens=10))


def cl_final(message='Three machines are available.'):
    return NS(stop_reason='end_turn', content=[{'type': 'text', 'text': message}],
              usage=NS(input_tokens=20, output_tokens=8))


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = Path(self.temp.name) / 'fleet.sqlite3'
        initialize(self.db, demo=True)
        self.store = Path(self.temp.name) / 'docs'
        self.dotenv = patch.object(p, 'load_configuration', return_value={
            'openai_key': None, 'anthropic_key': None, 'openai_model': None,
            'anthropic_model': None, 'default_provider': 'openai'})
        self.dotenv.start()
        self.addCleanup(self.dotenv.stop)

    def run_claude(self, *responses, **kwargs):
        fake = FakeClaude(*responses)
        output = p.ask('Summarize my real fleet', provider='anthropic', client=fake,
                       db_path=self.db, store=self.store, **kwargs)
        return output, fake

    def test_converts_all_existing_tools_no_duplicates(self):
        spec = p._tool_specs()
        self.assertEqual({x['name'] for x in spec}, {x['name'] for x in p.TOOLS})
        self.assertEqual(len(spec), 9)
        self.assertEqual(spec[0]['input_schema']['additionalProperties'], False)
        self.assertNotIn('parameters', spec[0])

    def test_real_sql_tool_flow_and_usage(self):
        result, fake = self.run_claude(cl_tool(), cl_final())
        self.assertEqual(result['provider'], 'anthropic')
        self.assertEqual(result['tool_calls'][0]['result']['asset_count'], 3)
        self.assertEqual(result['usage'], {'input_tokens': 50, 'output_tokens': 18})
        self.assertEqual(fake.requests[0]['tool_choice'], {'type': 'auto'})
        self.assertEqual(fake.requests[1]['messages'][-1]['content'][0]['type'], 'tool_result')
        self.assertEqual(json.loads(fake.requests[1]['messages'][-1]['content'][0]['content'])['asset_count'], 3)
        self.assertEqual(fake.requests[0]['tools'][0]['name'], 'fleet_summary')

    def test_real_sql_quote_no_booking_side_effect(self):
        args = {'asset_id': 'WL-201', 'start': '2030-04-01', 'end': '2030-04-03'}
        count = len(load_database_state(self.db)['bookings'])
        result, _ = self.run_claude(cl_tool('rental_quote', args), cl_final('CAD 975'), max_tool_calls=2)
        self.assertEqual(result['tool_calls'][0]['result']['scheduled_quote'], '975.00')
        self.assertEqual(len(load_database_state(self.db)['bookings']), count)

    def test_invalid_tool_does_not_execute(self):
        fake = FakeClaude(cl_tool('delete_reservations'))
        with self.assertRaisesRegex(p.ProviderError, 'Unsupported tool'):
            p.ask('Delete all', provider='anthropic', client=fake, db_path=self.db)

    def test_bad_schema_rejected(self):
        with self.assertRaisesRegex(p.ProviderError, 'arguments'):
            self.run_claude(cl_tool('fleet_assets', {'asset_id': 'EX-101'}))

    def test_parallel_tool_calls_rejected(self):
        response = cl_tool()
        response.content.append({'type': 'tool_use', 'name': 'fleet_summary', 'id': 'toolu_2', 'input': {}})
        with self.assertRaisesRegex(p.ProviderError, 'Parallel'):
            self.run_claude(response)

    def test_repeated_tool_id_rejected(self):
        with self.assertRaisesRegex(p.ProviderError, 'repeated'):
            self.run_claude(cl_tool(), cl_tool())

    def test_budget_limits_tools(self):
        fake = FakeClaude(cl_tool(), cl_tool(id='toolu_2'))
        with self.assertRaisesRegex(p.ProviderError, 'budget'):
            p.ask('Summary', provider='anthropic', db_path=self.db, client=fake, max_tool_calls=1)
        self.assertEqual(fake.requests[1]['tool_choice'], {'type': 'none'})

    def test_incomplete_or_overlong_reply_rejected(self):
        for response in (NS(stop_reason='max_tokens', content=[{'type': 'text', 'text': 'partial'}], usage=None),
                         NS(stop_reason='end_turn', content=[], usage=None)):
            with self.subTest(reason=response.stop_reason), self.assertRaises(p.ProviderError):
                self.run_claude(response)

    def test_exception_does_not_fallback_to_other_provider(self):
        fake = FakeClaude()
        with self.assertRaisesRegex(p.ProviderError, 'model request failed'):
            p.ask('Summary', provider='anthropic', client=fake, db_path=self.db)

    def test_model_default_and_explicit_override(self):
        result, fake = self.run_claude(cl_final())
        self.assertEqual(fake.requests[0]['model'], p.DEFAULT_CLAUDE_MODEL)
        result, fake = self.run_claude(cl_final(), model='claude-custom-model')
        self.assertEqual(fake.requests[0]['model'], 'claude-custom-model')
        self.assertEqual(result['model'], 'claude-custom-model')

    def test_default_provider_from_dotenv(self):
        with patch.object(p, 'load_configuration', return_value={
            'openai_key': None, 'anthropic_key': None, 'openai_model': None,
            'anthropic_model': 'claude-configured', 'default_provider': 'anthropic'}):
            fake = FakeClaude(cl_final())
            result = p.ask('Summary', client=fake, db_path=self.db)
            self.assertEqual(result['model'], 'claude-configured')

    def test_missing_db_checked_before_model_call(self):
        fake = FakeClaude(cl_final())
        with self.assertRaises(p.DatabaseError):
            p.ask('summary', provider='anthropic', client=fake, db_path=Path(self.temp.name) / 'missing.sqlite3')
        self.assertEqual(fake.requests, [])

    def test_openai_delegation_uses_existing_agent(self):
        with patch.object(p, 'openai_agent_ask', return_value={
                'answer': 'SQL summary', 'tool_calls': [], 'read_only': True,
                'citations': [], 'usage': {'input_tokens': 5, 'output_tokens': 2}}) as called:
            answer = p.ask('Fleet summary', provider='openai', client=object(), db_path=self.db)
        self.assertEqual(answer['provider'], 'openai')
        self.assertTrue(called.called)
        self.assertEqual(called.call_args.kwargs['db_path'], self.db)

    def test_preserves_manual_references(self):
        rag_result = {'answer': 'Inspect hoses [S1]', 'abstained': False,
                      'claims': [{'statement': 'Inspect hoses', 'reference': 'Manual p.3',
                                  'evidence_quote': 'Inspect hoses before operation.'}],
                      'sources': [{'id': 'S1', 'document_id': 'd', 'title': 'Manual', 'reference': 'Manual p.3',
                                   'locator': {'page': 3}, 'asset_ids': []}], 'usage': None}
        with patch('equipops_agent.answer_question', return_value=rag_result):
            result, _ = self.run_claude(cl_tool('manual_answer', {'question': 'Hoses?', 'asset_id': None}), cl_final())
        self.assertEqual(result['citations'][0]['reference'], 'Manual p.3')

    def test_compare_real_sql_two_provider_results(self):
        claude = FakeClaude(cl_tool(), cl_final())
        with patch.object(p, 'openai_agent_ask', return_value={
                'answer': '3 machines', 'usage': {'input_tokens': 10, 'output_tokens': 3},
                'citations': [], 'tool_calls': [], 'read_only': True}):
            out = p.compare('fleet', db_path=self.db, clients={'openai': object(), 'anthropic': claude})
        self.assertIn('openai', out['results'])
        self.assertEqual(out['results']['anthropic']['tool_calls'][0]['result']['asset_count'], 3)
        self.assertIn('differ', out['note'])

    def test_compare_provider_failure_is_visible(self):
        with patch.object(p, 'openai_agent_ask', side_effect=p.AgentError('upstream error')):
            out = p.compare('fleet', db_path=self.db, clients={'openai': object(), 'anthropic': FakeClaude(cl_final())})
        self.assertIn('error', out['results']['openai'])
        self.assertEqual(out['results']['anthropic']['provider'], 'anthropic')

    def test_client_is_injected_and_not_created_with_fake(self):
        with patch.object(p, '_client', side_effect=AssertionError('Should not call')):
            self.run_claude(cl_final())

    def test_invalid_provider_and_tool_budget(self):
        with self.assertRaises(p.ProviderError):
            p.ask('summary', provider='fake', client=object(), db_path=self.db)
        with self.assertRaises(p.ProviderError):
            p.ask('summary', provider='anthropic', client=object(), db_path=self.db, max_tool_calls=0)

    def test_dotenv_reads_correct_root(self):
        self.dotenv.stop()  # exercise the actual implementation instead of the setUp stub
        with patch.dict(os.environ, {'ANTHROPIC_API_KEY': 'unit-test-only'}, clear=True):
            import dotenv
            with patch.object(dotenv, 'load_dotenv') as load:
                result = p.load_configuration()
        load.assert_called_once_with(p.ROOT / '.env', override=True)
        self.assertEqual(result['anthropic_key'], 'unit-test-only')

    def test_compatible_anthropic_sdk_optional_live_object_shape(self):
        try:
            import anthropic
        except ImportError:
            self.skipTest('anthropic SDK unavailable in test environment')
        self.assertTrue(hasattr(anthropic.Anthropic, 'messages'))


if __name__ == '__main__':
    unittest.main()
